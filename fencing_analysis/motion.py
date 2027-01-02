"""Turn raw detections into tracks, speeds and accelerations for each fencer."""

import numpy as np
import pandas as pd

SIDES = ("left", "right")
PARTS = {"hand": "hand", "frontleg": "foot", "torso": "torso"}

# Tracking
SKIP_COST = 1.4  # cost of leaving a frame without a detection
JUMP_COST = 0.0006  # cost per pixel per second of movement between frames
MAX_SPEED = 3000.0  # pixels per second; anything faster is a different object
MAX_GAP = 0.3  # seconds a track can be lost before distance stops mattering

# Speed
HALF_WINDOW = 0.08  # seconds either side used to measure speed
MIN_SHARE = 2 / 3  # share of the frames in that window that need a detection


def camera_transforms(camera: pd.DataFrame) -> dict[int, np.ndarray]:
    """Chain the frame-to-frame steps so every frame maps onto the first one."""
    total = np.eye(3)
    transforms = {}
    for row in camera.sort_values("frame").itertuples():
        step = np.array([[row.a, -row.b, row.tx], [row.b, row.a, row.ty], [0, 0, 1]])
        total = total @ step
        transforms[row.frame] = total.copy()
    return transforms


def since_last_cut(camera: pd.DataFrame) -> pd.DataFrame:
    """Keep the frames filmed from the same view as the touch itself.

    The camera can't be followed when the video switches to another view.
    Positions and sizes from before that can't be compared with those after it.
    """
    lost = camera.frame[~camera.tracked.astype(bool)]
    return camera if lost.empty else camera[camera.frame >= lost.max()]


def add_centres(detections: pd.DataFrame, camera: pd.DataFrame) -> pd.DataFrame:
    """Add each box's centre (x, y), with the camera's own movement removed."""
    transforms = camera_transforms(camera)
    centre_x = (detections.x1 + detections.x2) / 2
    centre_y = (detections.y1 + detections.y2) / 2
    points = [
        (transforms[frame] @ (x, y, 1.0))[:2]
        for frame, x, y in zip(detections.frame, centre_x, centre_y, strict=True)
    ]
    out = detections.copy()
    out[["x", "y"]] = np.array(points).reshape(-1, 2)
    return out


def dividing_line(detections: pd.DataFrame, frames: np.ndarray, reach: int = 5) -> np.ndarray:
    """Find the x position halfway between the two fencers in each frame.

    Torsos and legs from nearby frames are pooled and split into two groups.
    The model often confuses its left_ and right_ labels, so only position is
    used to tell the fencers apart.
    """
    body = detections[~detections.part.str.contains("hand")]
    lines = np.full(len(frames), np.nan)
    for i, frame in enumerate(frames):
        near = body[(body.frame - frame).abs() <= reach]
        if len(near) < 4:
            continue
        x, weight = near.x.to_numpy(), near.confidence.to_numpy()
        low, high = x.min(), x.max()
        for _ in range(10):
            is_left = np.abs(x - low) <= np.abs(x - high)
            if is_left.all() or not is_left.any():
                break
            low = np.average(x[is_left], weights=weight[is_left])
            high = np.average(x[~is_left], weights=weight[~is_left])
        lines[i] = (low + high) / 2
    return pd.Series(lines).interpolate(limit_direction="both").to_numpy()


def best_track(candidates: pd.DataFrame, frames: np.ndarray, fps: float) -> np.ndarray:
    """Pick at most one detection per frame so that the path is smooth.

    Finds the cheapest path through the detections: confident boxes are cheap,
    big jumps are expensive, and skipping a frame has a fixed cost. Returns an
    array with an (x, y) for every frame number from the first to the last, with NaN
    where nothing was chosen.
    """
    length = frames[-1] - frames[0] + 1
    track = np.full((length, 2), np.nan)
    if candidates.empty:
        return track
    rows = candidates.sort_values("frame")
    index = rows.frame.to_numpy() - frames[0]
    points = rows[["x", "y"]].to_numpy()
    own_cost = 1 - rows.confidence.to_numpy()

    cost = own_cost + SKIP_COST * index
    parent = np.full(len(rows), -1)
    for i in range(len(rows)):
        earlier = np.flatnonzero(index[:i] < index[i])
        if not len(earlier):
            continue
        gap = index[i] - index[earlier]
        distance = np.linalg.norm(points[earlier] - points[i], axis=1)
        speed = distance / gap * fps
        lost = gap > MAX_GAP * fps
        allowed = (speed <= MAX_SPEED) | lost
        step = np.where(lost, 1.0, JUMP_COST * speed)
        through = cost[earlier] + SKIP_COST * (gap - 1) + step + own_cost[i]
        through[~allowed] = np.inf
        best = through.argmin()
        if through[best] < cost[i]:
            cost[i], parent[i] = through[best], earlier[best]

    i = int((cost + SKIP_COST * (length - 1 - index)).argmin())
    while i >= 0:
        track[index[i]] = points[i]
        i = parent[i]
    return track


def velocity(track: np.ndarray, fps: float) -> np.ndarray:
    """Measure velocity by fitting a straight line to a short window of points.

    Comparing neighbouring frames turns every wobble of a detection box into
    speed. A fit over about 0.18 s (9 frames at 50 fps) averages that out. Frames
    without enough real detections around them stay NaN: nothing is filled in.
    """
    half = max(2, round(HALF_WINDOW * fps))
    needed = int(np.ceil((2 * half + 1) * MIN_SHARE))
    result = np.full_like(track, np.nan)
    for i in range(len(track)):
        start = max(0, i - half)
        window = track[start : i + half + 1]
        seen = ~np.isnan(window[:, 0])
        times = (np.flatnonzero(seen) + start - i) / fps
        if seen.sum() < needed or times[0] > 0 or times[-1] < 0:
            continue
        result[i] = np.polyfit(times, window[seen], 1)[0]
    return result


def fencer_height(rows: pd.DataFrame, transforms: dict[int, np.ndarray]) -> float:
    """Return a fencer's usual body height in pixels, at the zoom of the first frame."""
    zoom = np.array([np.hypot(*transforms[frame][:2, 0]) for frame in rows.frame])
    heights = (rows.body_height.to_numpy(dtype=float) * zoom)[rows.body_height.notna()]
    return float(np.median(heights)) if len(heights) else np.nan


def frame_measurements(
    detections: pd.DataFrame, camera: pd.DataFrame, fps: float, min_confidence: float = 0.05
) -> pd.DataFrame:
    """Return one row per touch, frame, fencer and body part.

    Speeds are in body heights per second, using each fencer's own height, so
    they don't depend on how close the camera was. `forward_speed` is horizontal
    and positive towards the opponent. `x`, `y` and `body_height` are in pixels.
    Nothing is measured before the last switch to another camera view.
    """
    tables = []
    for touch, touch_camera in camera.groupby("touch"):
        frames = np.arange(touch_camera.frame.min(), touch_camera.frame.max() + 1)
        touch_camera = since_last_cut(touch_camera)
        chosen = detections[(detections.touch == touch) & (detections.confidence >= min_confidence)]
        chosen = chosen[chosen.frame >= touch_camera.frame.min()]
        chosen = add_centres(chosen, touch_camera)
        if (chosen.fencer == "").any():
            line = dividing_line(chosen, frames)
            on_left = chosen.x.to_numpy() < line[chosen.frame.to_numpy() - frames[0]]
        else:
            on_left = (chosen.fencer == "left").to_numpy()
        kind = chosen.part.str.split("_").str[1]
        transforms = camera_transforms(touch_camera)
        heights = {
            side: fencer_height(chosen[on_left == (side == "left")], transforms) for side in SIDES
        }
        for side in SIDES:
            other = heights["right" if side == "left" else "left"]
            height = other if np.isnan(heights[side]) else heights[side]
            forward = 1 if side == "left" else -1
            for name, part in PARTS.items():
                mine = chosen[(kind == name) & (on_left == (side == "left"))]
                track = best_track(mine, frames, fps)
                speed = velocity(track, fps) / height
                tables.append(
                    pd.DataFrame(
                        {
                            "touch": touch,
                            "frame": frames,
                            "seconds_to_touch": (frames - frames[-1]) / fps,
                            "fencer": side,
                            "part": part,
                            "x": track[:, 0],
                            "y": track[:, 1],
                            "body_height": height,
                            "speed": np.linalg.norm(speed, axis=1),
                            "forward_speed": forward * speed[:, 0],
                        }
                    )
                )
    return pd.concat(tables, ignore_index=True)
