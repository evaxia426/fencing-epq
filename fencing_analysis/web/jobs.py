"""Analyse uploaded videos one at a time in the background, and remember how each is going.

Every analysis has its own folder, which holds the video, the tables and graphs,
a clip of every touch, and status.json.
"""

import json
import queue
import re
import secrets
import shutil
import threading
import time
import traceback
from pathlib import Path

import pandas as pd

from ..touches import NoTouchesError, find_touches, make_table

ID = re.compile(r"[0-9a-f]{16}")
BUSY = ("queued", "running")
TRAINED_MODEL = Path(__file__).parents[2] / "models" / "fencing_yolov8n.pt"


class Stopped(Exception):
    """The analysis was deleted or stopped while it was running."""


class Library:
    """All the analyses in one folder."""

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.states: dict[str, dict] = {}
        for path in folder.iterdir():
            if not ID.fullmatch(path.name):
                continue
            try:
                state = json.loads((path / "status.json").read_text())
            except (OSError, ValueError):
                continue  # an upload that never finished
            if state["state"] in BUSY:
                state.update(
                    state="stopped", message="The website was closed before this finished."
                )
            self.states[path.name] = state

    def path(self, key: str) -> Path:
        return self.folder / key

    def all(self) -> list[dict]:
        with self.lock:
            return sorted(
                (dict(state) for state in self.states.values()), key=lambda state: -state["created"]
            )

    def get(self, key: str) -> dict | None:
        with self.lock:
            return dict(self.states[key]) if key in self.states else None

    def new_folder(self) -> str:
        key = secrets.token_hex(8)
        self.path(key).mkdir()
        return key

    def add(self, key: str, **state) -> None:
        with self.lock:
            self.states[key] = {"id": key, "created": time.time(), **state}
            self.save(key)

    def update(self, key: str, save: bool = True, **changes) -> None:
        with self.lock:
            if key not in self.states:
                raise Stopped
            self.states[key].update(changes)
            if save:
                self.save(key)

    def save(self, key: str) -> None:
        path = self.path(key) / "status.json"
        draft = path.with_suffix(".tmp")
        draft.write_text(json.dumps(self.states[key], indent=1))
        draft.replace(path)

    def remove(self, key: str) -> None:
        with self.lock:
            self.states.pop(key, None)
        shutil.rmtree(self.path(key), ignore_errors=True)


class Worker:
    """Runs the analyses, one after another, in a background thread."""

    def __init__(self, library: Library):
        self.library = library
        self.waiting: queue.Queue[str] = queue.Queue()
        self.models: dict[str, object] = {}
        threading.Thread(target=self.run, daemon=True).start()

    def add(self, key: str, **changes) -> None:
        self.library.update(
            key, state="queued", step="Waiting to start", progress=0.0, message="", **changes
        )
        self.waiting.put(key)

    def run(self) -> None:
        while True:
            key = self.waiting.get()
            try:
                self.library.update(key, state="running")
                analyse(self.library, key, self.model)
                self.library.update(key, state="done", step="", progress=1.0, touches_wanted=None)
            except Stopped:
                shutil.rmtree(self.library.path(key), ignore_errors=True)
            except NoTouchesError:
                self.finish(key, "needs_touches", "")
            except Exception as error:
                traceback.print_exc()
                known = isinstance(error, ValueError) and error.args
                self.finish(key, "failed", str(error) if known else f"Unexpected error: {error!r}")

    def finish(self, key: str, state: str, message: str) -> None:
        try:
            self.library.update(key, state=state, step="", message=message)
        except Stopped:
            shutil.rmtree(self.library.path(key), ignore_errors=True)

    def model(self, name: str):
        if name not in self.models:
            from ..detection import PoseModel, TrainedModel

            self.models[name] = TrainedModel(TRAINED_MODEL) if name == "trained" else PoseModel()
        return self.models[name]


def clip_name(seconds: float) -> str:
    """Clips are named by time, so they still fit after the touches are renumbered."""
    return f"clip_{round(seconds * 1000):08d}.mp4"


def saved_rows(folder: Path, touches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, set]:
    """Return the detections and camera rows that an earlier run already has for these touches.

    Following the fencers is the slow part, so it's only done again for new times.
    """
    names = [folder / name for name in ("touches.csv", "detections.csv", "camera.csv")]
    if not all(name.exists() for name in names):
        return pd.DataFrame(), pd.DataFrame(), set()
    old, detections, camera = map(pd.read_csv, names)
    numbers = dict(zip(touches.seconds, touches.touch, strict=True))
    renumber = {
        row.touch: numbers[row.seconds] for row in old.itertuples() if row.seconds in numbers
    }
    kept = []
    for table in (detections, camera):
        rows = table[table.touch.isin(renumber)].copy()
        rows["touch"] = rows.touch.map(renumber)
        kept.append(rows)
    return *kept, set(renumber.values())


def analyse(library: Library, key: str, get_model) -> None:
    """Do the whole analysis of one video, or redo it with corrected touches."""
    from ..detection import analyse_touches, frame_rate
    from ..plots import save_clip
    from ..report import measure

    state, folder = library.get(key), library.path(key)
    if state is None:
        raise Stopped
    video = folder / state["video"]

    def step(text: str):
        library.update(key, step=text, progress=0.0)
        return lambda share: library.update(key, save=False, progress=round(share, 3))

    wanted = state.get("touches_wanted")
    if wanted:
        touches = make_table([(seconds, scorer) for seconds, scorer in wanted])
        source = "typed"
    else:
        progress = step("Finding the touches")
        touches = find_touches(video, light_delay=state["light_delay"], progress=progress)
        source = "found"

    detections, camera, ready = saved_rows(folder, touches)
    new = touches[~touches.touch.isin(ready)]
    if len(new):
        progress = step("Following the fencers")
        found = analyse_touches(video, new, get_model(state["detector"]), progress)
        found[1].insert(2, "fps", frame_rate(video))
        detections = pd.concat([part for part in (detections, found[0]) if len(part)] or [found[0]])
        camera = pd.concat([part for part in (camera, found[1]) if len(part)])
    if detections.empty:
        raise ValueError(
            "The two fencers couldn't be found before any of the touches. The video needs to show "
            "both of them from the side."
        )

    progress = step("Saving a clip of each touch")
    for done, touch in enumerate(touches.itertuples()):
        clip = folder / clip_name(touch.seconds)
        if not clip.exists():
            rows = detections[(detections.touch == touch.touch) & (detections.confidence > 0.25)]
            draft = folder / "draft.mp4"
            save_clip(video, rows, touch, draft)
            draft.replace(clip)
        progress((done + 1) / len(touches))

    step("Measuring speeds and distances")
    touches.to_csv(folder / "touches.csv", index=False)
    detections.sort_values(["touch", "frame"]).to_csv(folder / "detections.csv", index=False)
    camera.sort_values(["touch", "frame"]).to_csv(folder / "camera.csv", index=False)
    measure(folder)
    current = {clip_name(seconds) for seconds in touches.seconds}
    for clip in folder.glob("clip_*.mp4"):
        if clip.name not in current:
            clip.unlink()
    library.update(key, touch_source=source)
