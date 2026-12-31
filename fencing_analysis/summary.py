"""Summarise each touch, and test whether the faster fencer tended to score."""

from math import comb

import numpy as np
import pandas as pd

from .motion import SIDES, velocity
from .timing import distance_summary, distances, who_moved_first

MIN_COVERAGE = 0.5  # share of frames that must be measured before comparing fencers
MIN_ADVANCE = 0.1  # body heights the midpoint must travel before calling it an advance


def torso_midpoint_shift(touch_frames: pd.DataFrame) -> float:
    """How far the midpoint between the torsos moved, in body heights (right is positive)."""
    torso = touch_frames[touch_frames.part == "torso"]
    midpoint = torso.pivot(index="frame", columns="fencer", values="x").mean(axis=1, skipna=False)
    midpoint = midpoint.dropna()
    if len(midpoint) < 10:
        return np.nan
    shift = midpoint.iloc[-5:].median() - midpoint.iloc[:5].median()
    return shift / torso.groupby("fencer").body_height.first().mean()


def advancing_fencer(shift: float) -> str:
    if np.isnan(shift):
        return "unknown"
    if abs(shift) < MIN_ADVANCE:
        return "neither"
    return "left" if shift > 0 else "right"


def peak_acceleration(forward_speed: np.ndarray, fps: float) -> float:
    """Largest forward acceleration, from line fits to the speed curve."""
    slope = velocity(np.column_stack([forward_speed, forward_speed]), fps)[:, 0]
    return np.nan if np.isnan(slope).all() else np.nanmax(slope)


def summarise(measurements: pd.DataFrame, touches: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Return one row per touch with speeds, accelerations and who was advancing."""
    rows = []
    for touch in touches.itertuples():
        frames = measurements[measurements.touch == touch.touch]
        shift = torso_midpoint_shift(frames)
        row = {
            "touch": touch.touch,
            "scorer": touch.scorer,
            "advancing": advancing_fencer(shift),
            "midpoint_shift": shift,
            **who_moved_first(frames),
            **distance_summary(distances(frames), fps),
        }
        for part in ("hand", "foot"):
            for side in SIDES:
                track = frames[(frames.part == part) & (frames.fencer == side)].sort_values("frame")
                name = f"{side}_{part}"
                measured = track.speed.notna()
                row[f"{name}_mean_speed"] = track.speed.mean()
                row[f"{name}_peak_forward_speed"] = track.forward_speed.max()
                row[f"{name}_peak_acceleration"] = peak_acceleration(
                    track.forward_speed.to_numpy(), fps
                )
                row[f"{name}_coverage"] = measured.mean()
        rows.append(row)
    return pd.DataFrame(rows).round(2)


def poorly_seen(summary: pd.DataFrame) -> list[int]:
    """List the touches where a fencer's foot couldn't be followed half of the time."""
    worst = summary[[f"{side}_foot_coverage" for side in SIDES]].min(axis=1)
    return summary.touch[worst < MIN_COVERAGE].tolist()


def sign_test(successes: int, trials: int) -> float:
    """Two-sided p-value for a fair coin giving a split at least this uneven."""
    if trials == 0:
        return np.nan
    extreme = max(successes, trials - successes)
    tail = sum(comb(trials, k) for k in range(extreme, trials + 1)) / 2**trials
    return min(1.0, 2 * tail)


def compare_with_scorer(summary: pd.DataFrame) -> pd.DataFrame:
    """Count how often the fencer who was ahead on each measure got the touch.

    Only single-light touches are used, and only where both fencers were
    measured in at least half of the frames.
    """
    single = summary[summary.scorer.isin(SIDES)]
    rows = []
    for part in ("hand", "foot"):
        enough = (single[f"left_{part}_coverage"] >= MIN_COVERAGE) & (
            single[f"right_{part}_coverage"] >= MIN_COVERAGE
        )
        usable = single[enough]
        for measure in ("mean_speed", "peak_forward_speed", "peak_acceleration"):
            left, right = usable[f"left_{part}_{measure}"], usable[f"right_{part}_{measure}"]
            ahead = np.where(left > right, "left", "right")
            rows.append(
                (f"{part} {measure}".replace("_", " "), (ahead == usable.scorer).sum(), len(usable))
            )
    moving = single[single.advancing.isin(SIDES)]
    rows.append(("advancing", (moving.advancing == moving.scorer).sum(), len(moving)))
    first = single[single.moved_first.isin(SIDES)]
    rows.append(("moved first", (first.moved_first == first.scorer).sum(), len(first)))
    out = pd.DataFrame(rows, columns=["measure", "scored", "touches"])
    out["p_value"] = [
        round(sign_test(s, n), 2) for s, n in zip(out.scored, out.touches, strict=True)
    ]
    return out
