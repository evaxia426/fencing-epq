"""Decide when the touches happened, using the best source the video offers."""

import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from .buzzer import touches_from_buzzer
from .lights import touches_from_lights

SCORERS = ("left", "right", "both", "unknown")


class NoTouchesError(Exception):
    """Neither lights nor a buzzer could be found."""


def parse_time(text: str) -> float:
    """Read "83.5" or "1:23.5" or "1:02:03" as seconds."""
    if not re.fullmatch(r"(\d+:){0,2}\d+(\.\d+)?", text):
        raise ValueError(f'"{text}" is not a time. Write it like 1:23 or 83.5')
    seconds = 0.0
    for part in text.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def format_time(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:05.2f}"


def parse_touches(text: str) -> list[tuple[float, str]]:
    """Read typed-in touches, such as "0:36 left, 1:02 right, 1:40"."""
    touches = []
    for item in filter(None, (piece.strip() for piece in text.split(","))):
        time, _, scorer = item.partition(" ")
        scorer = scorer.strip().lower() or "unknown"
        if scorer not in SCORERS:
            raise ValueError(f'"{scorer}" is not a scorer. Use one of: {", ".join(SCORERS)}')
        touches.append((parse_time(time), scorer))
    return touches


def make_table(touches: list[tuple[float, str]], ignore: list[float] = ()) -> pd.DataFrame:
    """Number the touches in order, leaving out any within a second of an ignored time."""
    kept = [
        (seconds, scorer)
        for seconds, scorer in sorted(touches)
        if all(abs(seconds - other) > 1 for other in ignore)
    ]
    return pd.DataFrame(
        [(i, round(s, 3), format_time(s), scorer) for i, (s, scorer) in enumerate(kept, 1)],
        columns=["touch", "seconds", "time", "scorer"],
    )


def find_touches(
    path: str | Path,
    ignore: list[float] = (),
    tone: float | None = None,
    light_delay: float = 0.0,
    progress: Callable[[float], None] = lambda share: None,
) -> pd.DataFrame:
    """Return one row per touch: touch, seconds, time, scorer.

    Lights in the on-screen graphics are the most reliable, so they're tried
    first, and the sound of the scoring machine second. Giving a `tone` goes
    straight to the sound.

    Broadcasters often add the on-screen lights slightly after the lamp by the
    piste comes on. `light_delay` is that lag in seconds.
    """
    touches = None
    if tone is None:
        print("Looking for scoring lights in the on-screen graphics...", flush=True)
        touches = touches_from_lights(path, progress)
        if touches:
            touches = [(max(0.0, time - light_delay), scorer) for time, scorer in touches]
    if not touches:
        print("Listening for the scoring machine...", flush=True)
        touches = touches_from_buzzer(path, tone)
    if not touches:
        raise NoTouchesError(
            "No scoring lights or buzzer could be found in this video. Watch it, note when each "
            'touch lands, and pass the times in, like --at "0:36 left, 1:02 right"'
        )
    return make_table(touches, ignore)
