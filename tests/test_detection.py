import numpy as np
import pytest

from fencing_analysis.detection import PoseModel, body_height


def person(x, height=300, confidence=0.9):
    """A standing person's box and 17 joints, with arms and legs spread."""
    joints = np.zeros((17, 3), dtype=np.float32)
    joints[:, 2] = 0.9
    for joint, dx, y in (
        (5, -30, 0.2), (6, 30, 0.2), (11, -25, 0.5), (12, 25, 0.5),
        (9, -90, 0.3), (10, 90, 0.3), (15, -60, 1.0), (16, 60, 1.0),
    ):  # fmt: skip
        joints[joint, :2] = x + dx, 200 + y * height
    return np.array([x - 90, 200, x + 90, 200 + height, confidence, 0]), joints


def find(model, people, white):
    frame = np.full((720, 1280, 3), (40, 90, 40), np.uint8)
    for x in white:
        frame[200:600, x - 60 : x + 60] = 240
    boxes, joints = zip(*people, strict=True)
    return model.fencers(frame, np.array(boxes), np.array(joints))


def new_model():
    model = PoseModel.__new__(PoseModel)  # without loading the real network
    model.start_touch()
    return model


def test_picks_the_two_fencers_and_not_the_referee():
    people = [person(300), person(640), person(1000)]
    found = find(new_model(), people, white=[300, 1000])
    centres = {part[5]: (part[0] + part[2]) / 2 for part in found}
    assert centres == {
        "left_torso": 300, "left_hand": 390, "left_frontleg": 360,
        "right_torso": 1000, "right_hand": 910, "right_frontleg": 940,
    }  # fmt: skip


def test_remembers_who_is_who_when_one_fencer_leaves():
    model = new_model()
    assert find(model, [person(300)], white=[300]) == []  # not known yet
    find(model, [person(300), person(1000)], white=[300, 1000])
    found = find(model, [person(950)], white=[950])
    assert {part[6] for part in found} == {"right"}


def test_body_height_is_the_same_standing_and_crouching():
    def body(hip, knee, ankle, shoulder):
        joints = np.zeros((17, 3))
        for pair, point in (
            ((5, 6), shoulder),
            ((11, 12), hip),
            ((13, 14), knee),
            ((15, 16), ankle),
        ):
            joints[list(pair)] = *point, 0.9
        return joints

    standing = body((0, 0), (0, 100), (0, 200), (0, -120))
    crouching = body((0, 0), (60, 80), (0, 160), (72, -96))
    assert body_height(standing) == pytest.approx(320 / 0.779)
    assert body_height(crouching) == pytest.approx(body_height(standing))
    standing[[13, 14], 2] = 0.1  # both knees hidden
    assert np.isnan(body_height(standing))
