"""Turn saved detections into the tables and graphs of a whole video."""

from pathlib import Path

import pandas as pd

from .match_plots import plot_match
from .motion import frame_measurements
from .plots import plot_touch
from .summary import compare_with_scorer, poorly_seen, summarise


def remove_extra_touches(results: Path, last: int) -> None:
    """Remove graphs and clips left from an earlier run that had more touches."""
    for path in [*results.glob("touch_[0-9]*.png"), *results.glob("touch_[0-9]*.mp4")]:
        if path.stem[6:].isdigit() and int(path.stem[6:]) > last:
            path.unlink()


def measure(results: Path) -> None:
    """Turn the saved detections into tables and graphs."""
    touches = pd.read_csv(results / "touches.csv")
    detections = pd.read_csv(results / "detections.csv")
    if "body_height" not in detections:
        raise ValueError(
            "These detections were saved by an older version, without the fencers' body heights. "
            "Run the analyse command on the video again, with --touches to keep your touch list"
        )
    detections["fencer"] = detections.fencer.fillna("")
    camera = pd.read_csv(results / "camera.csv")
    fps = camera.fps.iloc[0]
    measurements = frame_measurements(detections, camera, fps)
    summary = summarise(measurements, touches, fps)
    comparison = compare_with_scorer(summary)
    measurements.round(3).to_csv(results / "measurements.csv", index=False)
    summary.to_csv(results / "summary.csv", index=False)
    comparison.to_csv(results / "comparison.csv", index=False)
    for touch in touches.itertuples():
        output = results / f"touch_{touch.touch:02d}.png"
        plot_touch(measurements, summary, touch.touch, output)
    remove_extra_touches(results, touches.touch.max())
    graphs = plot_match(summary, comparison, measurements, results)

    if comparison.touches.sum():
        print("\nHow often the fencer who was ahead on each measure scored:")
        print(comparison.to_string(index=False))
    else:
        print("\nNo touch has a known single scorer, so the fencers' speeds can't be compared")
        print("with who scored, and two of the match graphs can't be drawn. Put left, right or")
        print("both in the scorer column of touches.csv and run the analysis again with --touches.")
    poor = poorly_seen(summary)
    if poor:
        numbers = ", ".join(map(str, poor))
        print(f"\nA fencer was out of view or hard to follow before these touches: {numbers}")
    print(f"\nSaved the tables and a graph of every touch in {results}")
    print(f"Graphs of the whole match: {', '.join(graphs)}")
