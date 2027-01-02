import cv2
import numpy as np
import pandas as pd
import pytest

from fencing_analysis.detection import CAMERA_COLUMNS, DETECTION_COLUMNS
from fencing_analysis.motion import best_track, frame_measurements, velocity
from fencing_analysis.video import camera_step

FPS = 50.0
HEIGHT = 400.0  # pixels
FRAMES = np.arange(100, 201)


def make_touch(*, pan=0.0, left_speed=0.0, right_speed=0.0, drop=0.0, noise=0.0, seed=0):
    """Fake detections for two fencers, seen by a camera moving `pan` px per frame."""
    random = np.random.default_rng(seed)
    detections, camera = [], []
    for i, frame in enumerate(FRAMES):
        for side, start, speed in (("left", 500, left_speed), ("right", 1400, -right_speed)):
            forward = 1 if side == "left" else -1
            for part, reach, height in (
                ("hand", 120, 400),
                ("frontleg", 80, 600),
                ("torso", 0, 400),
            ):
                if random.random() < drop:
                    continue
                x = start + speed * i / FPS + forward * reach - pan * i + random.normal(0, noise)
                y = height + random.normal(0, noise)
                box = (x - 40, y - 40, x + 40, y + 40)
                detections.append((1, frame, *box, 0.8, f"right_{part}", "", HEIGHT))
        camera.append((1, frame, 1.0, 0.0, 0.0 if i == 0 else pan, 0.0, True))
    return (
        pd.DataFrame(detections, columns=DETECTION_COLUMNS),
        pd.DataFrame(camera, columns=CAMERA_COLUMNS),
    )


def mean_speed(measurements, side, part, column="speed"):
    rows = measurements[(measurements.fencer == side) & (measurements.part == part)]
    return rows[column].mean() * HEIGHT  # pixels per second


def test_recovers_known_speeds():
    result = frame_measurements(*make_touch(left_speed=200, right_speed=50), FPS)
    assert mean_speed(result, "left", "hand") == pytest.approx(200, abs=1)
    assert mean_speed(result, "right", "foot") == pytest.approx(50, abs=1)
    assert mean_speed(result, "right", "foot", "forward_speed") == pytest.approx(50, abs=1)


def test_panning_camera_does_not_add_speed():
    result = frame_measurements(*make_touch(pan=6.0), FPS)
    assert mean_speed(result, "left", "foot") == pytest.approx(0, abs=1)


def test_speed_does_not_depend_on_the_zoom():
    detections, camera = make_touch(left_speed=200)
    closer = detections.copy()
    closer[["x1", "y1", "x2", "y2", "body_height"]] *= 1.5
    one = frame_measurements(detections, camera, FPS)
    other = frame_measurements(closer, camera, FPS)
    assert mean_speed(one, "left", "hand") == pytest.approx(
        mean_speed(other, "left", "hand"), rel=0.01
    )


def test_still_fencer_with_shaky_boxes_stays_slow():
    detections, camera = make_touch(noise=3.0)
    result = frame_measurements(detections, camera, FPS)
    hand = detections[detections.part == "right_hand"]
    left = hand[hand.x1 < 900]
    naive = np.hypot(left.x1.diff(), left.y1.diff()).mean() * FPS
    assert mean_speed(result, "left", "hand") < naive / 4


def test_survives_missed_detections_without_filling_long_gaps():
    detections, camera = make_touch(left_speed=200, drop=0.15)
    detections = detections[~detections.frame.between(140, 160)]
    result = frame_measurements(detections, camera, FPS)
    assert mean_speed(result, "left", "hand") == pytest.approx(200, abs=2)
    gap = result[result.frame.between(145, 155)]
    assert gap.speed.isna().all()


def test_track_ignores_a_far_away_false_detection():
    points = pd.DataFrame({"frame": FRAMES, "x": 500.0, "y": 400.0, "confidence": 0.6})
    wrong = pd.DataFrame({"frame": [150], "x": [900.0], "y": [700.0], "confidence": [0.95]})
    track = best_track(pd.concat([points, wrong]), FRAMES, FPS)
    assert np.nanmax(track[:, 0]) == 500.0


def test_velocity_needs_enough_points():
    track = np.full((20, 2), np.nan)
    track[5:9] = 1.0
    assert np.isnan(velocity(track, FPS)).all()


def test_switching_to_a_closer_view_does_not_add_speed():
    detections, camera = make_touch(left_speed=200)
    cut = FRAMES[40]
    camera.loc[camera.frame == cut, "tracked"] = False
    wide = detections.frame < cut
    detections.loc[wide, ["x1", "y1", "x2", "y2", "body_height"]] /= 2.5
    result = frame_measurements(detections, camera, FPS)
    assert result[result.frame < cut].speed.isna().all()
    assert (result.body_height == HEIGHT).all()
    assert mean_speed(result, "left", "hand") == pytest.approx(200, abs=1)
    assert len(result) == len(FRAMES) * 6  # the frames before it stay in, empty


def test_camera_step_measures_a_shift():
    random = np.random.default_rng(1)
    noise = random.integers(0, 255, (68, 120), dtype=np.uint8)
    scene = cv2.resize(noise, (960, 544), interpolation=cv2.INTER_CUBIC)
    previous, current = scene[:, :900], scene[:, 7:907]
    matrix = camera_step(previous, current)
    assert matrix[0, 2] == pytest.approx(7, abs=0.2)
    assert matrix[1, 2] == pytest.approx(0, abs=0.2)


def test_camera_step_gives_up_on_a_blank_picture():
    blank = np.zeros((540, 960), dtype=np.uint8)
    assert camera_step(blank, blank) is None


def test_speed_does_not_depend_on_the_frame_rate():
    seconds = np.arange(60) / 30
    track = np.column_stack([300 * seconds, np.zeros(60)])
    assert velocity(track, 30.0)[30] == pytest.approx([300, 0], abs=0.1)


def test_knows_which_fencer_is_which_when_the_detector_says_so():
    detections, camera = make_touch(left_speed=200)
    left = (detections.x1 + detections.x2) / 2 < 1000
    # The left fencer reaches past the halfway line, as in close fencing.
    detections.loc[left & detections.part.str.contains("hand"), ["x1", "x2"]] += 600
    detections["fencer"] = np.where(left, "left", "right")
    result = frame_measurements(detections, camera, FPS)
    assert mean_speed(result, "left", "hand") == pytest.approx(200, abs=1)
