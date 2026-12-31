import numpy as np
import pandas as pd
import pytest

from fencing_analysis.timing import burst_start, distance_summary, distances, who_moved_first

FPS = 50.0
TIMES = np.arange(-100, 1) / FPS


def touch(left_start, right_start, height=400.0):
    """Two fencers 800 px apart. Each one's foot shoots forward at the given time."""
    tables = []
    for side, home, forward, start in (
        ("left", 500, 1, left_start),
        ("right", 1300, -1, right_start),
    ):
        moved = np.clip(TIMES - start, 0, None) * 2  # body heights
        for part in ("hand", "foot", "torso"):
            speed = np.where(TIMES >= start, 2.0, 0.0) if part == "foot" else np.zeros(len(TIMES))
            tables.append(
                pd.DataFrame(
                    {
                        "seconds_to_touch": TIMES,
                        "fencer": side,
                        "part": part,
                        "x": home + forward * moved * height,
                        "body_height": height,
                        "forward_speed": speed,
                    }
                )
            )
    return pd.concat(tables)


def test_finds_who_moved_first():
    result = who_moved_first(touch(-0.4, -0.2))
    assert result["moved_first"] == "left"
    assert result["head_start"] == pytest.approx(0.2)
    assert who_moved_first(touch(-0.2, -0.4))["moved_first"] == "right"
    assert who_moved_first(touch(-0.3, -0.26))["moved_first"] == "together"


def test_the_only_fencer_to_attack_counts_as_first():
    result = who_moved_first(touch(-0.4, 5))
    assert result["moved_first"] == "left"
    assert np.isnan(result["head_start"])
    assert who_moved_first(touch(5, 5))["moved_first"] == "neither"


def test_unknown_when_a_fencer_was_not_measured():
    frames = touch(-0.4, 5)
    frames.loc[frames.fencer == "right", "forward_speed"] = np.nan
    assert who_moved_first(frames)["moved_first"] == "unknown"


def test_start_is_unknown_after_a_gap_in_the_measurements():
    speed = np.where(TIMES >= -0.3, 2.0, 0.0)
    assert burst_start(speed, TIMES) == pytest.approx(-0.3)
    speed[TIMES < -0.3] = np.nan
    assert np.isnan(burst_start(speed, TIMES))


def test_a_small_movement_after_the_lunge_does_not_hide_it():
    speed = np.zeros(len(TIMES))
    speed[(TIMES >= -0.6) & (TIMES < -0.3)] = 3.0
    speed[TIMES >= -0.1] = 1.6
    assert burst_start(speed, TIMES) == pytest.approx(-0.6)


def test_distance_in_body_heights():
    result = distance_summary(distances(touch(-0.2, 5)), FPS)
    assert result["distance_1s_before"] == pytest.approx(2.0)
    assert result["distance_at_touch"] == pytest.approx(1.6)
    assert result["distance_closed"] == pytest.approx(0.4)
    assert result["peak_closing_speed"] == pytest.approx(2.0, abs=0.01)
