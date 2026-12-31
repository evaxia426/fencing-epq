"""Distance between the fencers, and which of them moved first."""

import numpy as np
import pandas as pd

from .motion import SIDES, velocity

LAST_SECOND = 1.0  # the part of a touch in which main actions are looked for
AT_THE_TOUCH = 0.1  # seconds; the distance is read from the last frames before the light

# A main action is a burst of forward movement of the hand or front foot that
# gets at least this fast, or about 2.7 m/s for someone who is 1.80 m tall. It
# starts where the speed first passes a share of the burst's own peak, which
# leaves out a slow approach just before it.
FAST = 1.5  # body heights per second
START_SHARE = 0.3
MIN_MEASURED = 0.8  # share of the last second needed to say that nothing happened
SAME_TIME = 0.08  # seconds; smaller differences can't be told apart reliably


def distances(touch_frames: pd.DataFrame) -> pd.Series:
    """Return the distance between the torsos, in body heights, by seconds to the touch."""
    torso = touch_frames[touch_frames.part == "torso"]
    table = torso.pivot(index="seconds_to_touch", columns="fencer", values=["x", "body_height"])
    gap = table["x"]["right"] - table["x"]["left"]
    return gap / table["body_height"].mean(axis=1)


def distance_summary(gap: pd.Series, fps: float) -> dict[str, float]:
    """Return how far apart the fencers were, and how quickly they came together."""

    def around(second: float) -> float:
        near = gap[np.abs(gap.index - second) <= AT_THE_TOUCH].dropna()
        return near.iloc[-1 if second == 0 else len(near) // 2] if len(near) else np.nan

    before, at_touch = around(-LAST_SECOND), around(0)
    closing = -velocity(np.column_stack([gap, gap]), fps)[:, 0]
    closing = closing[gap.index >= -LAST_SECOND]
    return {
        "distance_1s_before": before,
        "distance_at_touch": at_touch,
        "distance_closed": before - at_touch,
        "peak_closing_speed": np.nan if np.isnan(closing).all() else np.nanmax(closing),
    }


def burst_start(forward_speed: np.ndarray, times: np.ndarray) -> float:
    """Return when the fastest forward movement of the final second began.

    It's infinity if there was no such movement, and NaN if that can't be told
    because the fencer wasn't measured for long enough.
    """
    recent = times >= -LAST_SECOND
    speed = np.where(recent & ~np.isnan(forward_speed), forward_speed, -np.inf)
    i = int(speed.argmax())
    peak = speed[i]
    if peak < FAST:
        return np.inf if np.mean(~np.isnan(forward_speed[recent])) >= MIN_MEASURED else np.nan
    while i > 0 and forward_speed[i - 1] >= START_SHARE * peak:
        i -= 1
    # If the speed is unknown just before, the real start could be earlier.
    if i == 0 or np.isnan(forward_speed[i - 1]):
        return np.nan
    return times[i]


def start_of_action(touch_frames: pd.DataFrame, side: str) -> float:
    """Return when a fencer's main action began, with the hand or the foot."""
    moving = touch_frames[(touch_frames.fencer == side) & touch_frames.part.isin(["hand", "foot"])]
    speed = moving.pivot(index="seconds_to_touch", columns="part", values="forward_speed")
    return float(burst_start(speed.max(axis=1).to_numpy(), speed.index.to_numpy()))


def who_moved_first(touch_frames: pd.DataFrame) -> dict[str, float | str]:
    """Say which fencer's main action began first.

    A fencer who attacked while the other never did counts as first. In that
    case there's no head start to measure.
    """
    left, right = (start_of_action(touch_frames, side) for side in SIDES)
    if np.isnan([left, right]).any():
        first = "unknown"
    elif np.isinf([left, right]).all():
        first = "neither"
    elif abs(left - right) < SAME_TIME:
        first = "together"
    else:
        first = "left" if left < right else "right"
    both_moved = np.isfinite([left, right]).all()
    return {
        "left_start": left if np.isfinite(left) else np.nan,
        "right_start": right if np.isfinite(right) else np.nan,
        "moved_first": first,
        "head_start": abs(left - right) if both_moved else np.nan,
    }
