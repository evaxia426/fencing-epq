"""Find touches from the sound of the scoring machine.

A scoring machine makes a steady tone that is always the same note. That stands
out from voices, footwork and blades, so it works even if the lights aren't in
the picture. If a scoring lamp or scoreboard is in view, its colour says who
scored. Otherwise the scorer is unknown.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .video import camera_step, fixed_graphics, read_audio, read_frames

RATE = 16000
WINDOW = 1024  # 64 ms
STEP = 256  # 16 ms
LOWEST, HIGHEST = 1000, 6500  # Hz
MIN_LENGTH = 0.35  # seconds
MIN_REPEATS = 3
CHECK_LENGTH = 0.8  # seconds, shorter buzzes are too brief to check for a lamp
LAMP_WIDTH = 960
MIN_APART = 4  # seconds; fencers need longer than this to get ready again
LONG_TONE = 1.2  # seconds
SAME_LENGTH = 0.25  # seconds; how much tones of a fixed length seem to vary
MIN_LONG_TONES = 8


def tone_strength(sound: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (strength in dB above nearby notes, frequencies), per time step."""
    count = 1 + (len(sound) - WINDOW) // STEP
    window = np.hanning(WINDOW).astype(np.float32)
    frequencies = np.fft.rfftfreq(WINDOW, 1 / RATE)
    keep = (frequencies >= LOWEST) & (frequencies <= HIGHEST)
    level = np.empty((count, keep.sum()), dtype=np.float32)
    for first in range(0, count, 4000):  # in blocks, to save memory
        starts = np.arange(first, min(count, first + 4000)) * STEP
        block = sound[starts[:, None] + np.arange(WINDOW)] * window
        level[first : first + 4000] = np.abs(np.fft.rfft(block, axis=1))[:, keep]
    level = 20 * np.log10(level + 1e-6)
    # Compare each note with others 5 to 9 steps (80 to 140 Hz) away on both sides.
    neighbours = [np.roll(level, shift, axis=1) for shift in (-9, -7, -5, 5, 7, 9)]
    return level - np.max(neighbours, axis=0), frequencies[keep]


def runs(active: np.ndarray, join: int) -> list[tuple[int, int]]:
    """Return (start, end) of each stretch of True, bridging gaps up to `join`."""
    edges = np.flatnonzero(np.diff(np.r_[0, active.astype(int), 0]))
    joined: list[list[int]] = []
    for start, end in edges.reshape(-1, 2).tolist():
        if joined and start - joined[-1][1] <= join:
            joined[-1][1] = end
        else:
            joined.append([start, end])
    return [(start, end) for start, end in joined]


@dataclass
class Buzz:
    start: float  # seconds
    length: float
    strength: float  # dB above nearby notes


def buzzes_at(note: np.ndarray) -> list[Buzz]:
    found = []
    for start, end in runs(note > 8, join=4):
        length = (end - start) * STEP / RATE
        if length >= MIN_LENGTH:
            strength = float(np.median(note[start:end]))
            found.append(Buzz(start * STEP / RATE + WINDOW / RATE / 2, length, strength))
    return found


def times_together(ones: list[Buzz], others: list[Buzz]) -> int:
    """Count how many buzzes of one note start together with one of the other."""
    return sum(any(abs(one.start - other.start) < 0.5 for other in others) for one in ones)


def find_buzzes(sound: np.ndarray) -> list[tuple[float, list[Buzz]]]:
    """Return (note in Hz, buzzes) for every repeated tone, likeliest first.

    Halls often have several machines. The one being filmed is close to the
    camera, so its note should be the clearest, and fainter notes that sound
    along with the main one should still be heard.
    """
    if len(sound) < RATE:
        return []
    strength, frequencies = tone_strength(sound)
    notes = []
    for column in np.flatnonzero((strength > 12).sum(axis=0) * STEP / RATE > MIN_LENGTH):
        buzzes = buzzes_at(strength[:, column])
        if len(buzzes) >= MIN_REPEATS:
            loudest = sorted((buzz.strength for buzz in buzzes), reverse=True)
            notes.append(
                (float(np.mean(loudest[:MIN_REPEATS])), float(frequencies[column]), buzzes)
            )
    notes.sort(key=lambda note: -note[0])
    distinct: list[tuple[float, float, list[Buzz]]] = []
    for score, frequency, buzzes in notes:
        if all(abs(frequency - other) > 100 for _, other, _ in distinct):
            distinct.append((score, frequency, buzzes))

    def likelihood(note: tuple[float, float, list[Buzz]]) -> float:
        score, frequency, buzzes = note
        has_undertone = any(
            abs(other * 2 - frequency) < 60 and times_together(buzzes, quieter) >= MIN_REPEATS
            for _, other, quieter in distinct
        )
        return score + 5 * has_undertone

    ranked = sorted(distinct, key=likelihood, reverse=True)
    return [(frequency, buzzes) for _, frequency, buzzes in ranked]


def tone_level(sound: np.ndarray, frequency: float) -> np.ndarray:
    """Return how loud one note is in dB, per time step, with brief dips smoothed out."""
    wave = np.exp(-2j * np.pi * frequency * np.arange(WINDOW) / RATE) * np.hanning(WINDOW)
    wave = wave.astype(np.complex64)
    windows = np.lib.stride_tricks.sliding_window_view(sound, WINDOW)[::STEP]
    level = 20 * np.log10(np.abs(windows @ wave) + 1e-6)
    return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(level, 4, "edge"), 9), axis=1)


def touch_tones(sound: np.ndarray, frequency: float, buzzes: list[Buzz]) -> list[Buzz]:
    """Leave out other beeps of the same machine, if touches can be told apart by length.

    Many machines also beep when the clock starts or the score changes. A touch
    then sounds for a fixed time, often 2 seconds, and the other beeps are
    shorter. If there's no such pattern, all the buzzes are returned.
    """
    level = tone_level(sound, frequency)
    places = [int(round((buzz.start - WINDOW / RATE / 2) * RATE / STEP)) for buzz in buzzes]
    sizes = [max(1, round(buzz.length * RATE / STEP)) for buzz in buzzes]
    usual = np.median(
        [np.median(level[place : place + size]) for place, size in zip(places, sizes, strict=True)]
    )
    tones = [
        Buzz(start * STEP / RATE + WINDOW / RATE / 2, (end - start) * STEP / RATE, 0.0)
        for start, end in runs(level > usual - 9, join=9)
    ]
    lengths = np.array([tone.length for tone in tones if tone.length >= MIN_LENGTH])
    long = lengths[lengths >= LONG_TONE]
    if len(long) < MIN_LONG_TONES:
        return buzzes
    alike = [(np.abs(long - length) <= SAME_LENGTH).sum() for length in long]
    fixed = long[int(np.argmax(alike))]
    shortest = 0.7 * fixed  # noise can cut a tone short
    short = (lengths < shortest).sum()
    if max(alike) < max(MIN_LONG_TONES, 0.6 * len(long)) or short < max(alike):
        return buzzes
    return [tone for tone in tones if tone.length >= shortest]


def drop_repeats(buzzes: list[Buzz]) -> list[Buzz]:
    """Keep only the first of several buzzes in quick succession.

    Fencers can't get ready again that fast, so the rest are echoes of the same
    touch, or someone testing a weapon.
    """
    return [
        buzz
        for previous, buzz in zip([None, *buzzes], buzzes, strict=False)
        if previous is None or buzz.start - previous.start >= MIN_APART
    ]


def lamp_masks(frame: np.ndarray) -> dict[str, np.ndarray]:
    """Mark pixels that could be a lit lamp. Cameras often turn red lamps orange
    and green lamps turquoise, so the colours are wide."""
    hue, saturation, value = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    vivid = (saturation > 90) & (value > 150)
    # The middle of a bright green lamp is often overexposed, so nearly white.
    glaring = (value > 215) & (saturation > 25) & (hue > 70) & (hue < 100)
    return {
        "left": vivid & ((hue < 30) | (hue > 168)),
        "right": (vivid & (hue > 38) & (hue < 100)) | glaring,
    }


def lamps_lit(path: str | Path, start: float, ignore: np.ndarray) -> set[str]:
    """Say on which sides a wide patch lit up at the buzz and stayed lit during it."""
    frames = list(read_frames(path, LAMP_WIDTH, max(0.0, start - 0.8), start + 0.9, min_gap=0.1))
    if len(frames) < 6:
        return set()
    middle = min(range(len(frames)), key=lambda i: abs(frames[i][0] - start))
    reference = cv2.cvtColor(frames[middle][1], cv2.COLOR_BGR2GRAY)
    size = reference.shape[::-1]
    before, after = [], []
    for time, frame in frames:
        if -0.25 < time - start < 0.2:
            continue
        # Undo the camera's movement, so that a lamp stays in the same place.
        step = camera_step(reference, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if step is not None:
            steady = cv2.warpAffine(frame, step, size, borderValue=(128, 128, 128))
            (before if time < start else after).append(lamp_masks(steady))
    if len(before) < 2 or len(after) < 3:
        return set()

    sides = set()
    for side in ("left", "right"):
        was_lit = np.any([masks[side] for masks in before], axis=0).astype(np.uint8)
        is_lit = np.mean([masks[side] for masks in after], axis=0) > 0.7
        new = is_lit & ~ignore & (cv2.dilate(was_lit, np.ones((5, 5))) == 0)
        whole = cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3)))
        count, _, stats, _ = cv2.connectedComponentsWithStats(whole)
        for x, y, width, height, area in stats[1:count].tolist():
            inside = x > 2 and y > 2 and x + width < size[0] - 2 and y + height < size[1] - 2
            if inside and area > 200 and area > width * height / 2 and width > 1.5 * height:
                sides.add(side)
    return sides


def confirm_with_lamps(path: str | Path, buzzes: list[Buzz]) -> list[tuple[float, str]]:
    """Keep the buzzes during which a lamp lit up, and use its colour for the scorer."""
    ignore = fixed_graphics(path, LAMP_WIDTH)
    lit = {i: lamps_lit(path, buzz.start, ignore) for i, buzz in enumerate(buzzes)}
    return [
        (buzzes[index].start, "both" if len(sides) == 2 else next(iter(sides)))
        for index, sides in lit.items()
        if sides
    ]


def touches_from_buzzer(
    path: str | Path, tone: float | None = None
) -> list[tuple[float, str]] | None:
    sound = read_audio(path, RATE)
    notes = find_buzzes(sound)
    if tone is not None:
        notes = [note for note in notes if abs(note[0] - tone) <= 50]
    if not notes:
        return None
    frequency, buzzes = notes[0]
    print(f"Listening for a buzzer at {frequency:.0f} Hz, heard {len(buzzes)} times")
    if len(notes) > 1:
        others = ", ".join(f"{other:.0f}" for other, _ in notes[1:5])
        print(f"If that is another piste's buzzer, try --tone with one of: {others}")
    tones = touch_tones(sound, frequency, buzzes)
    if tones is not buzzes:
        print(f"{len(tones)} of them are long enough to be touches. The rest are shorter beeps")
    buzzes = drop_repeats(tones)
    longer = [buzz for buzz in buzzes if buzz.length >= CHECK_LENGTH]
    confirmed = confirm_with_lamps(path, longer)
    if len(confirmed) >= MIN_REPEATS:
        print(f"A scoring lamp lit up during {len(confirmed)} of them, so only those are used")
        return confirmed
    return [(buzz.start, "unknown") for buzz in buzzes]
