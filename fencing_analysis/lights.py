"""Find touches from scoring lights that stay in one place on the screen.

Nothing has to be set up by hand. The program looks for a red and a green patch
that switch on and off cleanly several times during the video, which is how the
lights in broadcast graphics behave.
"""

import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .video import read_frames, video_info

SCAN_WIDTH = 480
SCAN_GAP = 0.2  # seconds between scanned frames
MIN_FLASHES = 3
MIN_AREA = 12  # pixels, in the scanned picture
CLOCK_LOOKBACK = 1.2  # seconds
CLOCK_WIDTH = 1280  # digits are small, so the clock needs a sharper picture
DOUBLE_TOUCH_SECONDS = 0.3


@dataclass
class Light:
    mask: np.ndarray  # which pixels belong to the light
    on: np.ndarray  # whether it was on in each scanned frame
    top: float
    left: float


def colour_masks(frame: np.ndarray) -> dict[str, np.ndarray]:
    """Mark strongly red and strongly green pixels."""
    hue, saturation, value = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    vivid = (saturation > 140) & (value > 120)
    return {
        "red": vivid & ((hue < 12) | (hue > 168)),
        "green": vivid & (hue > 38) & (hue < 90),
    }


def rising_edges(on: np.ndarray) -> np.ndarray:
    return np.flatnonzero(on & ~np.r_[False, on[:-1]])


class FlashFinder:
    """Collect one colour's masks and find patches that flash on and off as one."""

    def __init__(self, shape: tuple[int, int]):
        self.shape = shape
        self.rows: list[bytes] = []
        self.on_count = np.zeros(shape, dtype=np.int32)
        self.flash_count = np.zeros(shape, dtype=np.int32)
        self.previous = np.ones(shape, dtype=bool)

    def add(self, mask: np.ndarray) -> None:
        self.on_count += mask
        self.flash_count += mask & ~self.previous
        self.previous = mask
        self.rows.append(zlib.compress(np.packbits(mask), 1))

    def lights(self) -> list[Light]:
        share = self.on_count / len(self.rows)
        maybe = (share > 0.002) & (share < 0.3) & (self.flash_count >= MIN_FLASHES)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(maybe.astype(np.uint8))
        patches = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA]
        flat = labels.ravel()
        area = np.bincount(flat, minlength=count)
        levels = np.empty((len(self.rows), count))
        for i, row in enumerate(self.rows):
            mask = np.unpackbits(np.frombuffer(zlib.decompress(row), np.uint8), count=flat.size)
            levels[i] = np.bincount(flat, weights=mask, minlength=count) / area

        lights = []
        for label in patches:
            level = levels[:, label]
            on = level > 0.6
            half_lit = ((level > 0.2) & (level < 0.8)).sum()
            # Graphics switch cleanly. Moving objects leave the patch half covered.
            if len(rising_edges(on)) < MIN_FLASHES or half_lit > 0.25 * on.sum():
                continue
            top, left = stats[label, cv2.CC_STAT_TOP], stats[label, cv2.CC_STAT_LEFT]
            lights.append(Light(labels == label, on, top, left))
        return lights


def pair_lights(reds: list[Light], greens: list[Light]) -> tuple[Light, Light] | None:
    """Choose the largest red and green pair that sit level with each other."""
    pairs = [
        (min(red.mask.sum(), green.mask.sum()), red, green)
        for red in reds
        for green in greens
        if abs(red.top - green.top) < 0.05 * SCAN_WIDTH and red.left < green.left
    ]
    return max(pairs, key=lambda pair: pair[0])[1:] if pairs else None


@dataclass
class Moment:
    """What a light looked like up close: when it came on, for whom, and the clock."""

    time: float
    scorer: str
    before: np.ndarray  # grey picture shortly before the light
    after: np.ndarray  # grey picture with the light on


def look_closely(path: str | Path, lights: dict[str, Light], rough: float) -> Moment | None:
    """Read every frame around a rough time to get the exact start and the scorer."""
    onsets, before, after = {}, None, None
    begin = max(0.0, rough - CLOCK_LOOKBACK - SCAN_GAP)
    end = rough + SCAN_GAP + DOUBLE_TOUCH_SECONDS
    for time, frame in read_frames(path, CLOCK_WIDTH, begin, end):
        if before is None:
            before = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if time < rough - 2 * SCAN_GAP:
            continue
        shape = next(iter(lights.values())).mask.shape
        masks = colour_masks(cv2.resize(frame, shape[::-1], interpolation=cv2.INTER_AREA))
        for colour, light in lights.items():
            if colour not in onsets and masks[colour][light.mask].mean() > 0.6:
                onsets[colour] = time
                if after is None:
                    after = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if not onsets:
        return None
    first = min(onsets.values())
    lit = [colour for colour, time in onsets.items() if time - first <= DOUBLE_TOUCH_SECONDS]
    scorer = "both" if len(lit) == 2 else {"red": "left", "green": "right"}[lit[0]]
    return Moment(first, scorer, before, after)


def clock_was_running(moments: list[Moment]) -> np.ndarray:
    """Say for each light whether the match clock moved just before it.

    The clock is found by comparing the picture shortly before each light with
    the picture when it came on. It's the small patch, inside graphics that
    otherwise never change, that differs most often. If there's no such patch,
    every light is accepted.
    """
    everything = np.ones(len(moments), dtype=bool)
    if len(moments) < 5:
        return everything
    changed = np.array([cv2.absdiff(moment.before, moment.after) > 60 for moment in moments])
    pictures = [picture for moment in moments for picture in (moment.before, moment.after)]
    middle = np.median(pictures, axis=0).astype(np.uint8)
    still = np.mean([cv2.absdiff(picture, middle) < 25 for picture in pictures], axis=0) > 0.8
    graphics = cv2.morphologyEx(still.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9)))
    often = (changed.mean(axis=0) >= 0.3) & (graphics > 0)
    joined = cv2.dilate(often.astype(np.uint8), np.ones((3, 9)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)

    best, best_share = everything, 0.6
    for label in range(1, count):
        x, y, width, height, _ = stats[label]
        surroundings = still[max(0, y - 4) : y + height + 4, max(0, x - 4) : x + width + 4]
        if width > CLOCK_WIDTH / 12 or height > CLOCK_WIDTH / 25 or surroundings.mean() < 0.5:
            continue
        running = changed[:, labels == label].sum(axis=1) >= 3
        if running.mean() > best_share:
            best, best_share = running, running.mean()
    return best


def touches_from_lights(
    path: str | Path, progress: Callable[[float], None] = lambda share: None
) -> list[tuple[float, str]] | None:
    """Return (time, scorer) for every touch, or None if no lights were found.

    `progress` is called with the share of the video that has been scanned.
    """
    times, finders = [], {}
    duration = video_info(path).duration
    for time, frame in read_frames(path, SCAN_WIDTH, min_gap=SCAN_GAP, quick=True):
        times.append(time)
        progress(min(1.0, time / duration))
        for colour, mask in colour_masks(frame).items():
            finders.setdefault(colour, FlashFinder(mask.shape)).add(mask)
    if len(times) < 10:
        return None
    pair = pair_lights(finders["red"].lights(), finders["green"].lights())
    if pair is None:
        return None
    lights = dict(zip(("red", "green"), pair, strict=True))
    starts = np.array(times)[rising_edges(pair[0].on | pair[1].on)]
    moments = [look_closely(path, lights, start) for start in starts]
    moments = [moment for moment in moments if moment is not None]
    running = clock_was_running(moments)
    if not running.all():
        print(f"Ignored {(~running).sum()} lights that came on while the clock was stopped")
    return [(moment.time, moment.scorer) for moment, ok in zip(moments, running, strict=True) if ok]
