import cv2
import numpy as np
import pytest

from fencing_analysis.buzzer import RATE, Buzz, drop_repeats, find_buzzes, touch_tones
from fencing_analysis.lights import touches_from_lights
from fencing_analysis.touches import make_table, parse_time, parse_touches


def test_finds_lights_without_being_told_where_they_are(tmp_path):
    """A moving picture with fixed graphics: a clock and two lights."""
    random = np.random.default_rng(0)
    scene = cv2.resize(random.integers(60, 180, (45, 200, 3), np.uint8), (1600, 360))
    # Start second, lights, and whether the clock is running
    flashes = [(6, "red"), (14, "green"), (22, "red"), (30, "both"), (38, "green"), (46, "red")]
    paused = 41, 51  # the last light comes on while the clock is stopped
    path = tmp_path / "match.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
    for i in range(560):
        second = i / 10
        shift = int(400 + 380 * np.sin(second))
        frame = scene[:, shift : shift + 640].copy()
        frame[300:340, 100:540] = 30
        clock = int(second) if second < paused[0] else paused[0]
        cv2.putText(frame, f"{clock:02d}", (300, 330), 0, 0.9, (255, 255, 255), 2)
        for start, colour in flashes:
            if start <= second < start + 2:
                if colour in ("red", "both"):
                    frame[305:335, 110:200] = (0, 0, 230)
                if colour in ("green", "both"):
                    frame[305:335, 440:530] = (0, 200, 0)
        writer.write(frame)
    writer.release()

    touches = touches_from_lights(path)
    assert [scorer for _, scorer in touches] == ["left", "right", "left", "both", "right"]
    assert [time for time, _ in touches] == pytest.approx([6, 14, 22, 30, 38], abs=0.11)


def test_no_lights_in_a_plain_video(tmp_path):
    path = tmp_path / "plain.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 180))
    for _ in range(100):
        writer.write(np.full((180, 320, 3), 90, np.uint8))
    writer.release()
    assert touches_from_lights(path) is None


def test_hears_the_nearest_buzzer():
    random = np.random.default_rng(0)
    sound = random.normal(0, 0.02, 40 * RATE)
    seconds = np.arange(len(sound)) / RATE
    for note, volume, starts in ((2700, 0.3, (5, 15, 30)), (4000, 0.03, (8, 20, 25, 35))):
        for start in starts:
            on = (seconds >= start) & (seconds < start + 1)
            sound[on] += volume * np.sin(2 * np.pi * note * seconds[on])
    frequency, buzzes = find_buzzes(sound.astype(np.float32))[0]
    assert frequency == pytest.approx(2700, abs=20)
    assert [buzz.start for buzz in buzzes] == pytest.approx([5, 15, 30], abs=0.06)


def test_silence_has_no_buzzes():
    assert find_buzzes(np.zeros(5 * RATE, dtype=np.float32)) == []


def test_reads_typed_times():
    assert parse_time("83.5") == 83.5
    assert parse_time("1:23.5") == 83.5
    assert parse_touches("0:36 left, 1:02 Right, 1:40") == [
        (36, "left"),
        (62, "right"),
        (100, "unknown"),
    ]
    with pytest.raises(ValueError, match="not a time"):
        parse_time("abc")
    with pytest.raises(ValueError, match="not a scorer"):
        parse_touches("0:36 middle")


def test_table_is_sorted_and_leaves_out_ignored_times():
    table = make_table([(62, "right"), (36, "left"), (855.02, "right")], ignore=[855])
    assert table.touch.tolist() == [1, 2]
    assert table.time.tolist() == ["0:36.00", "1:02.00"]


def beeps(tones):
    """Return 20 minutes of noise with (start, length) beeps, all of the same note."""
    sound = np.random.default_rng(0).normal(0, 0.02, 1200 * RATE).astype(np.float32)
    for start, length in tones:
        seconds = np.arange(int(length * RATE)) / RATE
        first = int(start * RATE)
        sound[first : first + len(seconds)] += 0.3 * np.sin(2 * np.pi * 3000 * seconds)
    return sound


def test_shorter_beeps_of_the_scoring_machine_are_left_out():
    touches = list(range(20, 1100, 90))
    others = [start + shift for start in touches for shift in (-12, 4, 6)]  # clock and score
    sound = beeps([(start, 2) for start in touches] + [(start, 0.7) for start in others])
    frequency, buzzes = find_buzzes(sound)[0]
    assert len(buzzes) == len(touches) + len(others)
    found = touch_tones(sound, frequency, buzzes)
    assert [buzz.start for buzz in found] == pytest.approx(touches, abs=0.06)


def test_buzzes_of_any_length_are_kept_if_they_are_all_touches():
    sound = beeps([(20 + 90 * i, 0.5 + 0.2 * i) for i in range(12)])
    frequency, buzzes = find_buzzes(sound)[0]
    assert touch_tones(sound, frequency, buzzes) is buzzes


def test_only_the_first_of_several_quick_buzzes_is_a_touch():
    starts = [10, 30, 33, 36, 39, 60]
    kept = drop_repeats([Buzz(start, 2, 10) for start in starts])
    assert [buzz.start for buzz in kept] == [10, 30, 60]
