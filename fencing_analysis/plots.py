"""Speed graphs and annotated clips."""

from fractions import Fraction
from pathlib import Path

import av
import cv2
import matplotlib.pyplot as plt
import pandas as pd

from .detection import READ_WIDTH, frame_rate, touch_frames
from .style import COLOURS, INK, LINES, MUTED, clean
from .timing import distances
from .video import FULL_WIDTH

OUTCOMES = {"both": "double touch", "unknown": "scorer unknown"}


def plot_touch(
    measurements: pd.DataFrame, summary: pd.DataFrame, touch: int, output: str | Path
) -> None:
    """Plot both fencers' speeds and the distance between them. Gaps mean "not measured"."""
    frames = measurements[measurements.touch == touch]
    facts = summary.set_index("touch").loc[touch]
    figure, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, layout="constrained")
    for axis, part in zip(axes, ("hand", "foot"), strict=False):
        for side, colour in COLOURS.items():
            track = frames[(frames.part == part) & (frames.fencer == side)]
            axis.plot(
                track.seconds_to_touch,
                track.speed,
                color=colour,
                linestyle=LINES[side],
                linewidth=2,
                label=f"{side} fencer",
            )
        axis.set_title(f"{part.capitalize()} speed (body heights per second)", fontsize=10)
        axis.set_ylim(bottom=0)
        clean(axis)

    gap = distances(frames)
    axes[2].plot(gap.index, gap, color=INK, linewidth=2)
    axes[2].set_title("Distance between the fencers (body heights)", fontsize=10)
    axes[2].set_ylim(bottom=0)
    clean(axes[2])
    for side, colour in COLOURS.items():
        start = facts[f"{side}_start"]
        if pd.notna(start):
            for axis in axes:
                axis.axvline(start, color=colour, linestyle=LINES[side], linewidth=1, alpha=0.7)

    axes[0].legend(frameon=False, ncols=2, loc="upper left")
    axes[2].set_xlabel("Seconds before the touch")
    outcome = OUTCOMES.get(facts.scorer, f"scored by the {facts.scorer} fencer")
    figure.suptitle(f"Touch {touch}: {outcome}", x=0.02, ha="left", fontsize=13)
    if pd.notna(facts.left_start) or pd.notna(facts.right_start):
        note = "Thin vertical lines show when each fencer's main action started"
        figure.supxlabel(note, x=0.02, ha="left", fontsize=9, color=MUTED)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def save_clip(video_path: str | Path, detections: pd.DataFrame, touch, output: str | Path) -> None:
    """Save a half-speed clip of one touch with the detected body parts drawn on it.

    It's saved as H.264, which web browsers can play.
    """
    fps = frame_rate(video_path)
    scale = READ_WIDTH / FULL_WIDTH
    time_base = Fraction(1, 90000)
    first = None
    with av.open(str(output), "w", options={"movflags": "faststart"}) as container:
        stream = container.add_stream("libx264", rate=Fraction(fps / 2).limit_denominator(1001))
        encoder = stream.codec_context
        encoder.pix_fmt = "yuv420p"
        encoder.options = {"crf": "23", "preset": "veryfast"}
        encoder.time_base = time_base
        for number, picture in touch_frames(video_path, touch.seconds, fps):
            if first is None:
                first = number
                encoder.height, encoder.width = picture.shape[:2]
            for box in detections[detections.frame == number].itertuples():
                colour = {"left": (72, 73, 227), "right": (0, 131, 0)}.get(
                    box.fencer, (0, 200, 255)
                )
                x1, y1, x2, y2 = (int(value * scale) for value in (box.x1, box.y1, box.x2, box.y2))
                cv2.rectangle(picture, (x1, y1), (x2, y2), colour, 2)
                name = box.part.split("_")[1].replace("frontleg", "front foot")
                cv2.putText(picture, name, (x1, y1 - 6), 0, 0.5, colour, 1, cv2.LINE_AA)
            frame = av.VideoFrame.from_ndarray(picture, format="bgr24")
            # Timed by frame number, so the clip stays in step with the graphs.
            frame.pts = round((number - first) * 2 / fps / time_base)
            frame.time_base = time_base
            container.mux(stream.encode(frame))
        if first is not None:
            container.mux(stream.encode(None))
