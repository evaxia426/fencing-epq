"""The web server. It only listens to this computer, so nobody else can open the site."""

import io
import shutil
import socket
import threading
import webbrowser
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, request, send_file

from ..match_plots import average_speeds, share_interval
from ..motion import SIDES
from ..summary import poorly_seen
from ..timing import distances
from ..touches import SCORERS
from ..video import video_info
from .jobs import BUSY, TRAINED_MODEL, Library, Worker, clip_name

STATIC = Path(__file__).parent / "static"
EXAMPLE = Path(__file__).parents[2] / "results" / "bern_2024"
VIDEO_TYPES = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mts")
TABLES = ("touches", "summary", "comparison", "measurements")
BLOCK = 1 << 20
MIN_TIME = 0.5  # seconds; a touch needs some video before it


def clean(table: pd.DataFrame) -> list[dict]:
    """Turn a table into rows for the browser, with None where nothing was measured."""
    return table.astype(object).where(table.notna(), None).to_dict("records")


def numbers(values) -> list[float | None]:
    return [None if np.isnan(value) else round(float(value), 2) for value in values]


def read_results(folder: Path) -> dict:
    """Collect everything the results page shows."""
    touches, summary, comparison, measurements = (
        pd.read_csv(folder / f"{name}.csv") for name in TABLES
    )
    comparison[["low", "high"]] = [
        share_interval(row.scored, row.touches) if row.touches else (np.nan, np.nan)
        for row in comparison.itertuples()
    ]
    tracks = {}
    for touch, frames in measurements.groupby("touch"):
        gap = distances(frames)
        track = {"times": numbers(gap.index), "distance": numbers(gap)}
        for (fencer, part), rows in frames[frames.part != "torso"].groupby(["fencer", "part"]):
            track[f"{fencer}_{part}"] = numbers(rows.sort_values("frame").speed)
        tracks[int(touch)] = track
    return {
        "touches": clean(touches),
        "summary": clean(summary),
        "comparison": clean(comparison),
        "tracks": tracks,
        "average": clean(average_speeds(measurements, summary)),
        "single_touches": int(summary.scorer.isin(SIDES).sum()),
        "poorly_seen": poorly_seen(summary),
    }


def read_wanted(data, duration: float) -> list[tuple[float, str]]:
    """Check the touches sent by the browser. The last one in the same place wins."""
    wanted = {}
    try:
        for item in data["touches"]:
            seconds, scorer = round(float(item["seconds"]), 3), item["scorer"]
            if scorer not in SCORERS or not MIN_TIME <= seconds <= duration + 0.1:
                raise ValueError
            wanted[seconds] = scorer
    except (KeyError, TypeError, ValueError):
        abort(400, "One of the touches has a time outside the video.")
    if not wanted:
        abort(400, "Add at least one touch first.")
    return sorted(wanted.items())


def create_app(data: Path, start_worker: bool = True) -> Flask:
    app = Flask(__name__, static_folder=str(STATIC), static_url_path="/static")
    # Other websites must not be able to reach this one through the visitor's browser.
    app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost"]
    library = Library(data.resolve())
    worker = Worker(library) if start_worker else None
    app.extensions["library"], app.extensions["worker"] = library, worker

    def find(key: str) -> dict:
        state = library.get(key)
        if state is None:
            abort(404, "This analysis doesn't exist. It may have been deleted.")
        return state

    def results_folder(key: str) -> Path:
        if key == "example":
            return EXAMPLE
        find(key)
        folder = library.path(key)
        if not (folder / "comparison.csv").exists():
            abort(404, "This video hasn't been analysed yet.")
        return folder

    @app.before_request
    def same_site_only():
        origin = request.headers.get("Origin")
        if request.method != "GET" and origin and urlsplit(origin).netloc != request.host:
            abort(403, "This request came from another website.")

    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    @app.errorhandler(409)
    @app.errorhandler(415)
    @app.errorhandler(413)
    def explain(error):
        return jsonify(error=error.description), error.code

    @app.get("/")
    @app.get("/a/<key>")
    @app.get("/a/<key>/touches")
    def page(key=None):
        return send_file(STATIC / "index.html", max_age=0)

    @app.get("/api/analyses")
    def listing():
        return jsonify(analyses=library.all(), example=EXAMPLE.is_dir())

    @app.post("/api/analyses")
    def upload():
        name = Path(request.args.get("name", "")).name or "video"
        suffix = Path(name).suffix.lower()
        if suffix not in VIDEO_TYPES:
            abort(415, f"This isn't a video type it can read. Use one of: {', '.join(VIDEO_TYPES)}")
        detector = request.args.get("detector", "pose")
        if detector not in ("pose", "trained"):
            abort(400, "There's no such tracking model.")
        if detector == "trained" and not TRAINED_MODEL.exists():
            abort(400, "The trained model file is missing from the models folder.")
        try:
            light_delay = float(request.args.get("light_delay") or 0)
        except ValueError:
            light_delay = -1
        if not 0 <= light_delay <= 5:
            abort(400, "The light delay must be between 0 and 5 seconds.")
        size = request.content_length or 0
        if size > shutil.disk_usage(library.folder).free - 500 * BLOCK:
            abort(413, "There isn't enough free space on this computer for the video.")

        key = library.new_folder()
        video = library.path(key) / f"video{suffix}"
        try:
            with video.open("wb") as file:
                while block := request.stream.read(BLOCK):
                    file.write(block)
            if not video.stat().st_size or video.stat().st_size != size:
                abort(400, "The video didn't arrive completely. Try again.")
            try:
                duration = video_info(video).duration
            except Exception:
                abort(415, "This file couldn't be read as a video. It may be damaged.")
        except BaseException:
            library.remove(key)
            raise
        library.add(
            key,
            name=Path(name).stem,
            video=video.name,
            duration=round(duration, 2),
            detector=detector,
            light_delay=light_delay,
            state="queued",
            touches_wanted=None,
        )
        if request.args.get("touches") == "mark":
            library.update(key, state="needs_touches", step="", message="marking")
        elif worker:
            worker.add(key)
        return jsonify(library.get(key)), 201

    @app.get("/api/analyses/<key>")
    def status(key):
        if key == "example":
            return jsonify(id=key, name="World Cup semi-final, Bern 2024", state="done")
        state = find(key)
        folder = library.path(key)
        table = folder / "touches.csv"
        state["touches"] = clean(pd.read_csv(table)) if table.exists() else []
        state["has_results"] = (folder / "comparison.csv").exists()
        return jsonify(state)

    @app.get("/api/analyses/<key>/results")
    def results(key):
        folder = results_folder(key)
        out = read_results(folder)
        for touch in out["touches"]:
            name = clip_name(touch["seconds"])
            has_clip = (folder / name).exists()
            touch["clip"] = f"/api/analyses/{key}/clips/{name}" if has_clip else None
        return jsonify(out)

    @app.post("/api/analyses/<key>/run")
    def run(key):
        """Analyse again: with the touches in the request, or as before if there are none."""
        state = find(key)
        if state["state"] in BUSY:
            abort(409, "This video is already being analysed.")
        body = request.get_json(silent=True)
        wanted = read_wanted(body, state["duration"]) if body else state["touches_wanted"]
        library.update(key, touches_wanted=wanted)
        if worker:
            worker.add(key)
        return jsonify(library.get(key))

    @app.delete("/api/analyses/<key>")
    def delete(key):
        find(key)
        library.remove(key)
        return "", 204

    @app.get("/api/analyses/<key>/video")
    def video(key):
        return send_file(library.path(key) / find(key)["video"], conditional=True)

    @app.get("/api/analyses/<key>/clips/<name>")
    def clip(key, name):
        find(key)
        path = library.path(key) / name
        if path.parent != library.path(key) or path.suffix != ".mp4" or not path.is_file():
            abort(404, "There's no clip of this touch.")
        return send_file(path, conditional=True)

    @app.get("/api/analyses/<key>/download")
    def download(key):
        """Everything except the video itself, in one zip file."""
        folder = results_folder(key)
        name = "bern_2024" if key == "example" else find(key)["name"]
        touches = pd.read_csv(folder / "touches.csv")
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted([*folder.glob("*.csv"), *folder.glob("*.png")]):
                archive.write(path, f"{name}/{path.name}")
            for touch in touches.itertuples():
                path = folder / clip_name(touch.seconds)
                if path.exists():
                    archive.write(path, f"{name}/touch_{touch.touch:02d}.mp4")
        out.seek(0)
        return send_file(out, "application/zip", as_attachment=True, download_name=f"{name}.zip")

    return app


def free_port(first: int) -> int:
    """Return the first port from `first` that no other program is using."""
    for port in range(first, first + 20):
        with socket.socket() as probe:
            probe.settimeout(0.5)
            if probe.connect_ex(("127.0.0.1", port)):
                return port
    raise ValueError(f"Ports {first} to {first + 19} are all in use. Choose another with --port")


def serve(data: Path, port: int, open_browser: bool) -> None:
    import logging

    from werkzeug.serving import make_server

    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    port = free_port(port)
    server = make_server("127.0.0.1", port, create_app(data), threaded=True)
    address = f"http://127.0.0.1:{port}"
    print(f"The website is open at {address}")
    print("Keep this window open while you use it. Press Ctrl + C to close it.", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, [address]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nThe website is closed.")
