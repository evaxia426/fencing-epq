"""Fast video reading, and following the camera.

Jumping to a frame is slow, because the decoder has to restart from the last
key frame each time. Everything here reads forwards instead, on all CPU cores.
"""

import itertools
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np

FULL_WIDTH = 1920  # positions are given as if every video were this wide


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    duration: float  # seconds
    width: int
    height: int
    has_audio: bool


def open_video(path: str | Path) -> av.container.InputContainer:
    if not Path(path).is_file():
        raise FileNotFoundError(f"There is no video at {path}")
    container = av.open(str(path))
    if not container.streams.video:
        raise ValueError(f"{path} has no video in it")
    return container


def video_info(path: str | Path) -> VideoInfo:
    with open_video(path) as container:
        stream = container.streams.video[0]
        size = stream.codec_context
        return VideoInfo(
            fps=float(stream.average_rate),
            duration=container.duration / av.time_base,
            width=size.width,
            height=size.height,
            has_audio=bool(container.streams.audio),
        )


def upright(frame: av.VideoFrame, width: int) -> np.ndarray:
    """Scale a frame to `width`, turned the way the phone or camera says it should be."""
    turns = round(frame.rotation / 90) % 4
    if turns % 2:
        size = {"height": width, "width": round(frame.width * width / frame.height / 2) * 2}
    else:
        size = {"width": width, "height": round(frame.height * width / frame.width / 2) * 2}
    picture = frame.to_ndarray(format="bgr24", **size)
    return np.rot90(picture, turns).copy() if turns else picture


def read_frames(
    path: str | Path,
    width: int,
    start: float = 0.0,
    end: float = float("inf"),
    min_gap: float = 0.0,
    quick: bool = False,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (time in seconds, BGR image) between two times, scaled to `width`.

    `min_gap` skips frames closer together than that many seconds. `quick`
    also skips frames that the decoder can leave out without breaking others.
    """
    with open_video(path) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        if quick:
            stream.codec_context.skip_frame = "NONREF"
        if start > 0:
            container.seek(int(start / stream.time_base), stream=stream)
        previous = -np.inf
        for frame in container.decode(stream):
            if frame.time is None or frame.time < start - 1e-6:
                continue
            if frame.time > end + 1e-6:
                break
            if frame.time - previous < min_gap - 1e-3:
                continue
            previous = frame.time
            yield frame.time, upright(frame, width)


def read_audio(path: str | Path, rate: int = 16000) -> np.ndarray:
    """Return the soundtrack as one mono channel, or an empty array."""
    with open_video(path) as container:
        if not container.streams.audio:
            return np.zeros(0, dtype=np.float32)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
        pieces = []
        for frame in container.decode(container.streams.audio[0]):
            pieces += [part.to_ndarray().ravel() for part in resampler.resample(frame)]
    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)


def fixed_graphics(path: str | Path, width: int) -> np.ndarray:
    """Mark logos and captions, which stay put when the camera moves.

    If most of the picture never changes, the camera is on a stand. Then there
    is nothing to tell apart, and nothing is marked.
    """
    duration = video_info(path).duration
    frames = [
        frame
        for time in np.linspace(0.03 * duration, 0.95 * duration, 16)
        for _, frame in itertools.islice(read_frames(path, width, time), 1)
    ]
    middle = np.median(frames, axis=0).astype(np.uint8)
    same = [cv2.absdiff(frame, middle).max(axis=2) < 30 for frame in frames]
    fixed = np.mean(same, axis=0) > 0.95
    if fixed.mean() > 0.5:
        return np.zeros_like(fixed)
    return cv2.dilate(fixed.astype(np.uint8), np.ones((7, 7))) > 0


def camera_step(
    previous: np.ndarray,
    current: np.ndarray,
    boxes: Iterable = (),
    background: np.ndarray | None = None,
) -> np.ndarray | None:
    """Estimate the transform that maps the current grey frame onto the previous one.

    It follows background points only: people are masked out using their
    detected boxes, and RANSAC drops anything else that moves differently.
    Returns a 2x3 similarity matrix, or None when it can't be estimated.
    """
    mask = np.full_like(current, 255)
    if background is not None:
        mask[~background] = 0
    margin = current.shape[1] // 40
    for x1, y1, x2, y2 in boxes:
        top, left = max(0, int(y1) - margin), max(0, int(x1) - margin)
        mask[top : max(0, int(y2) + margin), left : max(0, int(x2) + margin)] = 0

    points = cv2.goodFeaturesToTrack(current, 300, 0.01, 8, mask=mask)
    if points is None or len(points) < 10:
        return None
    moved, status, _ = cv2.calcOpticalFlowPyrLK(current, previous, points, None)
    good = status.ravel() == 1
    if good.sum() < 10:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(
        points[good], moved[good], ransacReprojThreshold=1.0
    )
    if matrix is None or inliers.sum() < 10:
        return None
    return matrix
