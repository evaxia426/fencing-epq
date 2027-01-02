"""Find the fencers' hands, feet and torsos before each touch, and follow the camera."""

from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .video import FULL_WIDTH, camera_step, fixed_graphics, read_frames, video_info

DETECTION_COLUMNS = [
    "touch", "frame", "x1", "y1", "x2", "y2", "confidence", "part", "fencer", "body_height",
]  # fmt: skip
CAMERA_COLUMNS = ["touch", "frame", "a", "b", "tx", "ty", "tracked"]
SECONDS_BEFORE_TOUCH = 2.0
READ_WIDTH = 1280  # sharp enough to find hands, and much quicker than full size
CAMERA_WIDTH = 960
MAX_FPS = 50  # faster videos are thinned out
BATCH = 8

# Where the pose model puts each joint
SHOULDERS_AND_HIPS = [5, 6, 11, 12]
WRISTS = [9, 10]
ANKLES = [15, 16]
LEGS = ([11, 13, 15], [12, 14, 16])  # hip, knee, ankle
MIN_JOINT_CONFIDENCE = 0.3
JOINT_BOX = 25  # half the size of the box drawn around a joint, in pixels

# Body height can't be read off a crouching fencer, so it's worked out from bone
# lengths. From shoulder to ankle is 77.9% of the height of an average adult
# (Winter, Biomechanics and Motor Control of Human Movement).
SHOULDER_TO_ANKLE = 0.779
# The trained model finds no joints. Its torso boxes came out at 1/3.75 of the
# height that the pose model gave for the same fencers in the Bern match.
HEIGHT_PER_TORSO_BOX = 3.75


def pick_device() -> str:
    """Use the graphics chip if there is one. It's much faster than the processor."""
    import torch

    if torch.cuda.is_available():
        return "0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class TrainedModel:
    """The model trained for the EPQ, which knows hands, legs and torsos.

    It works best on broadcast footage like the pictures it was trained on. It
    mixes up left and right, so the fencers are told apart later by position.
    """

    def __init__(self, path: str | Path):
        from ultralytics import YOLO

        self.model = YOLO(str(path))
        self.device = pick_device()

    def start_touch(self) -> None:
        pass

    def find(self, frames: list[np.ndarray]) -> list[list[tuple]]:
        results = self.model(frames, conf=0.05, verbose=False, device=self.device)
        found = []
        for result in results:
            parts = []
            for x1, y1, x2, y2, confidence, kind in result.boxes.data.tolist():
                name = result.names[int(kind)]
                sure = "torso" in name and confidence > 0.5
                height = (y2 - y1) * HEIGHT_PER_TORSO_BOX if sure else np.nan
                parts.append((x1, y1, x2, y2, confidence, name, "", height))
            found.append(parts)
        return found


class PoseModel:
    """A general model of the human body, which works on most kinds of footage.

    It finds everyone in the picture, so the two fencers have to be chosen.
    """

    def __init__(self, path: str | Path = "yolo11n-pose.pt"):
        from ultralytics import YOLO

        self.model = YOLO(str(path))
        self.device = pick_device()
        self.last_seen: dict[str, float] = {}

    def start_touch(self) -> None:
        self.last_seen = {}

    def find(self, frames: list[np.ndarray]) -> list[list[tuple]]:
        results = self.model(frames, conf=0.2, verbose=False, device=self.device, imgsz=960)
        return [
            self.fencers(
                frame, result.boxes.data.cpu().numpy(), result.keypoints.data.cpu().numpy()
            )
            for frame, result in zip(frames, results, strict=True)
        ]

    def fencers(self, frame: np.ndarray, boxes: np.ndarray, joints: np.ndarray) -> list[tuple]:
        people = []
        for box, body in zip(boxes, joints, strict=True):
            if len(body) and (body[SHOULDERS_AND_HIPS, 2] > MIN_JOINT_CONFIDENCE).sum() >= 3:
                torso = body[SHOULDERS_AND_HIPS]
                size = box[3] - box[1]
                score = size * box[4] * (0.2 + whiteness(frame, torso[:, :2]))
                people.append((score, torso[:, 0].mean(), body))
        if not people:
            return []
        people.sort(key=lambda person: -person[0])
        # Anyone far less likely than the best match is a referee or a spectator.
        people = [person for person in people[:2] if person[0] > 0.35 * people[0][0]]

        if len(people) == 2:
            people.sort(key=lambda person: person[1])
            sides = ["left", "right"]
        elif len(self.last_seen) == 2:
            x = people[0][1]
            sides = [min(self.last_seen, key=lambda side: abs(self.last_seen[side] - x))]
        else:
            return []

        found = []
        for side, (_, x, body) in zip(sides, people, strict=True):
            self.last_seen[side] = x
            found += body_parts(body, side)
        return found


def whiteness(frame: np.ndarray, corners: np.ndarray) -> float:
    """Say how much of a torso is white, since fencers wear white."""
    left, top = np.maximum(corners.min(axis=0), 0).astype(int)
    right, bottom = np.ceil(corners.max(axis=0)).astype(int) + 1
    patch = frame[top:bottom, left:right]
    if not patch.size:
        return 0.0
    _, saturation, value = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    return float(((saturation < 70) & (value > 120)).mean())


def body_height(body: np.ndarray) -> float:
    """Work out how tall a fencer is in the picture, however they're standing."""
    if body[SHOULDERS_AND_HIPS, 2].min() <= MIN_JOINT_CONFIDENCE:
        return np.nan
    points = body[:, :2]
    legs = [
        np.linalg.norm(np.diff(points[leg], axis=0), axis=1).sum()
        for leg in LEGS
        if body[leg, 2].min() > MIN_JOINT_CONFIDENCE
    ]
    if not legs:
        return np.nan
    trunk = np.linalg.norm(points[[5, 6]].mean(axis=0) - points[[11, 12]].mean(axis=0))
    # A leg pointing towards the camera looks short, so the longer one is right.
    return float((trunk + max(legs)) / SHOULDER_TO_ANKLE)


def body_parts(body: np.ndarray, side: str) -> list[tuple]:
    """Turn joints into a torso, a weapon hand and a front foot.

    The weapon hand and the front foot are the ones nearer to the opponent.
    """

    def front(joints: list[int]) -> np.ndarray | None:
        seen = [body[joint] for joint in joints if body[joint, 2] > MIN_JOINT_CONFIDENCE]
        if len(seen) < len(joints):
            return None  # the one that's hidden might be the front one
        return max(seen, key=lambda joint: joint[0] if side == "left" else -joint[0])

    height = body_height(body)
    found = []
    for part, joint in (
        ("torso", body[SHOULDERS_AND_HIPS].mean(axis=0)),
        ("hand", front(WRISTS)),
        ("frontleg", front(ANKLES)),
    ):
        if joint is not None:
            x, y, confidence = map(float, joint)
            box = (x - JOINT_BOX, y - JOINT_BOX, x + JOINT_BOX, y + JOINT_BOX)
            found.append((*box, confidence, f"{side}_{part}", side, height))
    return found


def frame_rate(video_path: str | Path) -> float:
    """The rate at which frames are analysed, at most MAX_FPS."""
    fps = video_info(video_path).fps
    return fps / np.ceil(fps / MAX_FPS - 0.05)


def touch_frames(
    video_path: str | Path, touch_time: float, fps: float
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame number, picture) for the seconds leading up to a touch."""
    start = max(0.0, touch_time - SECONDS_BEFORE_TOUCH)
    previous = -1
    for time, picture in read_frames(video_path, READ_WIDTH, start, touch_time, 0.8 / fps):
        frame = round(time * fps)
        if frame > previous:  # phones don't always space their frames evenly
            yield frame, picture
            previous = frame


def analyse_touches(
    video_path: str | Path,
    touches: pd.DataFrame,
    model,
    progress: Callable[[float], None] = lambda share: None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (detections, camera) for every frame before every touch.

    Positions are given as if the video were 1920 pixels wide. Each camera row
    holds [[a, -b, tx], [b, a, ty]], which maps that frame onto the one before
    it. `tracked` is False where the camera couldn't be followed and no
    movement was assumed. `progress` is called with the share of the work done.
    """
    fps = frame_rate(video_path)
    background = ~fixed_graphics(video_path, CAMERA_WIDTH)
    scale = FULL_WIDTH / READ_WIDTH
    camera_scale = FULL_WIDTH / CAMERA_WIDTH
    detections, camera = [], []
    for done, touch in enumerate(touches.itertuples()):
        model.start_touch()
        numbered = list(touch_frames(video_path, touch.seconds, fps))
        pictures = [picture for _, picture in numbered]
        found = []
        for first in range(0, len(pictures), BATCH):
            found += model.find(pictures[first : first + BATCH])
            progress((done + len(found) / len(pictures)) / len(touches))

        previous = None
        for (frame, picture), parts in zip(numbered, found, strict=True):
            boxes = np.array([part[:4] for part in parts]).reshape(-1, 4) * scale
            for box, part in zip(boxes, parts, strict=True):
                detections.append((touch.touch, frame, *box, *part[4:7], part[7] * scale))
            small = cv2.resize(picture, background.shape[::-1], interpolation=cv2.INTER_AREA)
            grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            step = None
            if previous is not None:
                step = camera_step(previous, grey, boxes / camera_scale, background)
            tracked = previous is None or step is not None
            if step is None:
                step = np.eye(2, 3)
            tx, ty = step[:, 2] * camera_scale
            camera.append((touch.touch, frame, step[0, 0], step[1, 0], tx, ty, tracked))
            previous = grey
        print(f"Touch {touch.touch} of {len(touches)} done", flush=True)
    return (
        pd.DataFrame(detections, columns=DETECTION_COLUMNS).round(2),
        pd.DataFrame(camera, columns=CAMERA_COLUMNS).round(6),
    )
