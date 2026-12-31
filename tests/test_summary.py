import numpy as np
import pandas as pd
import pytest

from fencing_analysis.summary import advancing_fencer, compare_with_scorer, sign_test


def test_sign_test_matches_known_values():
    assert sign_test(11, 22) == 1.0
    assert sign_test(5, 5) == pytest.approx(0.0625)
    assert np.isnan(sign_test(0, 0))


def test_advancing_fencer():
    assert advancing_fencer(0.5) == "left"
    assert advancing_fencer(-0.5) == "right"
    assert advancing_fencer(0.05) == "neither"
    assert advancing_fencer(float("nan")) == "unknown"


def test_comparison_skips_double_touches_and_poor_coverage():
    row = {"advancing": "left", "moved_first": "right"}
    for part in ("hand", "foot"):
        for side, value in (("left", 200.0), ("right", 100.0)):
            for measure in ("mean_speed", "peak_forward_speed", "peak_acceleration"):
                row[f"{side}_{part}_{measure}"] = value
            row[f"{side}_{part}_coverage"] = 0.9
    summary = pd.DataFrame(
        [
            {**row, "scorer": "left"},
            {**row, "scorer": "both"},
            {**row, "scorer": "right", "right_hand_coverage": 0.1},
        ]
    )
    result = compare_with_scorer(summary).set_index("measure")
    assert tuple(result.loc["hand mean speed", ["scored", "touches"]]) == (1, 1)
    assert tuple(result.loc["foot mean speed", ["scored", "touches"]]) == (1, 2)
    assert tuple(result.loc["advancing", ["scored", "touches"]]) == (1, 2)
    assert tuple(result.loc["moved first", ["scored", "touches"]]) == (1, 2)
