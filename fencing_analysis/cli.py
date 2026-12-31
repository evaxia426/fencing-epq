"""Command line: python -m fencing_analysis <analyse|touches|measure>."""

import argparse
from pathlib import Path

import pandas as pd

from .picker import choose_video
from .touches import NoTouchesError, find_touches, make_table, parse_time, parse_touches

TRAINED_MODEL = Path(__file__).parent.parent / "models" / "fencing_yolov8n.pt"
SAVED_TOUCHES = Path("saved")  # stands for the touches.csv in the results folder


def get_touches(args) -> pd.DataFrame:
    if args.at:
        return make_table(parse_touches(args.at))
    if getattr(args, "touches", None):
        saved = args.touches == SAVED_TOUCHES
        table = pd.read_csv(args.results / "touches.csv" if saved else args.touches)
        return make_table(list(zip(table.seconds, table.scorer, strict=True)))
    ignore = [parse_time(time) for time in args.ignore]
    return find_touches(args.video, ignore, args.tone, args.light_delay)


def cmd_touches(args) -> None:
    touches = get_touches(args)
    if touches.empty:
        raise ValueError("There are no touches to analyse")
    args.results.mkdir(parents=True, exist_ok=True)
    output = args.results / "touches.csv"
    table = touches.to_csv(index=False)
    if output.exists() and output.read_text() != table:
        output.replace(args.results / "touches_previous.csv")  # it may hold corrections
        print("Kept the earlier list of touches as touches_previous.csv")
    output.write_text(table)
    print(touches[["touch", "time", "scorer"]].to_string(index=False))
    print(f"Saved {args.results / 'touches.csv'}. Check it, because some may be missing or wrong.")


def cmd_analyse(args) -> None:
    from .detection import PoseModel, TrainedModel, analyse_touches, frame_rate

    cmd_touches(args)
    touches = pd.read_csv(args.results / "touches.csv")
    model = PoseModel() if args.detector == "pose" else TrainedModel(TRAINED_MODEL)
    detections, camera = analyse_touches(args.video, touches, model)
    if detections.empty:
        raise ValueError("The two fencers couldn't be found before any of the touches")
    detections.to_csv(args.results / "detections.csv", index=False)
    camera.insert(2, "fps", frame_rate(args.video))
    camera.to_csv(args.results / "camera.csv", index=False)
    cmd_measure(args)
    if args.clips:
        from .plots import save_clip

        for touch in touches.itertuples():
            chosen = detections[(detections.touch == touch.touch) & (detections.confidence > 0.25)]
            save_clip(args.video, chosen, touch, args.results / f"touch_{touch.touch:02d}.mp4")
        print(f"Saved a clip of every touch in {args.results}")


def remove_extra_touches(results: Path, last: int) -> None:
    """Remove graphs and clips left from an earlier run that had more touches."""
    for path in [*results.glob("touch_[0-9]*.png"), *results.glob("touch_[0-9]*.mp4")]:
        if path.stem[6:].isdigit() and int(path.stem[6:]) > last:
            path.unlink()


def cmd_measure(args) -> None:
    from .match_plots import plot_match
    from .motion import frame_measurements
    from .plots import plot_touch
    from .summary import compare_with_scorer, poorly_seen, summarise

    touches = pd.read_csv(args.results / "touches.csv")
    detections = pd.read_csv(args.results / "detections.csv")
    if "body_height" not in detections:
        raise ValueError(
            "These detections were saved by an older version, without the fencers' body heights. "
            "Run the analyse command on the video again, with --touches to keep your touch list"
        )
    detections["fencer"] = detections.fencer.fillna("")
    camera = pd.read_csv(args.results / "camera.csv")
    fps = camera.fps.iloc[0]
    measurements = frame_measurements(detections, camera, fps)
    summary = summarise(measurements, touches, fps)
    comparison = compare_with_scorer(summary)
    measurements.round(3).to_csv(args.results / "measurements.csv", index=False)
    summary.to_csv(args.results / "summary.csv", index=False)
    comparison.to_csv(args.results / "comparison.csv", index=False)
    for touch in touches.itertuples():
        output = args.results / f"touch_{touch.touch:02d}.png"
        plot_touch(measurements, summary, touch.touch, output)
    remove_extra_touches(args.results, touches.touch.max())
    graphs = plot_match(summary, comparison, measurements, args.results)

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
    print(f"\nSaved the tables and a graph of every touch in {args.results}")
    print(f"Graphs of the whole match: {', '.join(graphs)}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fencing_analysis", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add_video_command(name, function, help_text):
        command = commands.add_parser(name, help=help_text)
        command.set_defaults(function=function)
        command.add_argument(
            "video", type=Path, nargs="?", help="leave out to choose one in a window"
        )
        command.add_argument("--results", type=Path, help="default: results/<name of the video>")
        command.add_argument("--at", help='touches you noted, like "0:36 left, 1:02 right, 1:40"')
        command.add_argument(
            "--ignore", nargs="+", default=[], help="times of lights to leave out, like 14:15"
        )
        command.add_argument("--tone", type=float, help="note of the scoring machine, in Hz")
        command.add_argument(
            "--light-delay",
            type=float,
            default=0.0,
            help="seconds the on-screen lights lag behind the lamp by the piste, like 0.2",
        )
        return command

    add_video_command("touches", cmd_touches, "only find the touches")
    analyse = add_video_command("analyse", cmd_analyse, "do the whole analysis of a video")
    analyse.add_argument(
        "--touches",
        type=Path,
        nargs="?",
        const=SAVED_TOUCHES,
        help="use a corrected touches.csv, by default the one from the last run on this video",
    )
    analyse.add_argument(
        "--detector",
        choices=("pose", "trained"),
        default="pose",
        help="pose works on most videos; trained is the model made for the EPQ",
    )
    analyse.add_argument("--clips", action="store_true", help="also save a video of each touch")
    measure = commands.add_parser("measure", help="redo the measurements from saved detections")
    measure.set_defaults(function=cmd_measure)
    measure.add_argument("results", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command != "measure" and args.video is None:
            args.video = choose_video()
            print(f"Chosen video: {args.video}", flush=True)
        if args.results is None:
            args.results = Path("results") / args.video.stem
        args.function(args)
    except (FileNotFoundError, NoTouchesError, ValueError) as error:
        raise SystemExit(str(error)) from None
