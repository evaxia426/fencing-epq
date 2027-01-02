import io
import time
import zipfile

import cv2
import numpy as np
import pytest

from fencing_analysis.web import create_app
from fencing_analysis.web.jobs import Library, Worker


class FakeModel:
    """Finds two fencers walking towards each other, without a real model."""

    def __init__(self):
        self.frames = 0

    def start_touch(self):
        self.step = 0

    def find(self, frames):
        found = []
        for _ in frames:
            self.step += 1
            self.frames += 1
            parts = []
            for side, x in (("left", 300 + 3 * self.step), ("right", 900 - 2 * self.step)):
                for part, y in (("torso", 300), ("hand", 320), ("frontleg", 450)):
                    box = (x - 25, y - 25, x + 25, y + 25)
                    parts.append((*box, 0.9, f"{side}_{part}", side, 300.0))
            found.append(parts)
        return found


@pytest.fixture
def video(tmp_path):
    """A silent six-second video without lights."""
    path = tmp_path / "bout.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360))
    background = np.random.default_rng(1).integers(0, 255, (360, 640, 3), np.uint8)
    for _ in range(150):
        writer.write(background)
    writer.release()
    return path.read_bytes()


@pytest.fixture
def model(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(Worker, "model", lambda self, name: fake)
    return fake


@pytest.fixture
def client(tmp_path, model):
    return create_app(tmp_path / "data").test_client()


def wait(client, key):
    for _ in range(300):
        state = client.get(f"/api/analyses/{key}").json
        if state["state"] not in ("queued", "running"):
            return state
        time.sleep(0.1)
    raise AssertionError("The analysis never finished")


def add(client, video, **options):
    answer = client.post(
        "/api/analyses", query_string={"name": "My bout.mp4", **options}, data=video
    )
    assert answer.status_code == 201, answer.json
    return answer.json["id"]


def run(client, key, *touches):
    rows = [{"seconds": seconds, "scorer": scorer} for seconds, scorer in touches]
    return client.post(f"/api/analyses/{key}/run", json={"touches": rows})


def test_marking_and_then_correcting_touches(client, video, model):
    key = add(client, video)
    assert wait(client, key)["state"] == "needs_touches"  # it has no lights and no sound

    assert run(client, key, (3, "left"), (5, "unknown")).status_code == 200
    state = wait(client, key)
    assert (state["state"], state["message"]) == ("done", "")
    results = client.get(f"/api/analyses/{key}/results").json
    assert [touch["scorer"] for touch in results["touches"]] == ["left", "unknown"]
    assert results["summary"][0]["left_hand_mean_speed"] > 0
    clip = client.get(results["touches"][1]["clip"], headers={"Range": "bytes=0-99"})
    assert (clip.status_code, len(clip.data)) == (206, 100)

    # A touch at the very start is added, and the other two aren't tracked again.
    frames = model.frames
    run(client, key, (0.5, "both"), (3, "right"), (5, "left"))
    assert wait(client, key)["state"] == "done"
    assert model.frames - frames < 20
    results = client.get(f"/api/analyses/{key}/results").json
    assert [touch["scorer"] for touch in results["touches"]] == ["both", "right", "left"]
    assert len(results["tracks"]["3"]["times"]) == 51

    names = zipfile.ZipFile(io.BytesIO(client.get(f"/api/analyses/{key}/download").data)).namelist()
    assert {"My bout/touch_03.mp4", "My bout/touch_03.png", "My bout/summary.csv"} <= set(names)
    assert not any("video" in name for name in names)


def test_a_fencer_who_is_never_seen(client, video, monkeypatch, model):
    monkeypatch.setattr(model, "find", lambda frames: [[] for _ in frames])
    key = add(client, video, touches="mark")
    run(client, key, (3, "left"))
    state = wait(client, key)
    assert state["state"] == "failed"
    assert "couldn't be found" in state["message"]


def test_one_touch_without_any_fencers(client, video, monkeypatch, model):
    real, calls = model.find, []

    def only_first(frames):
        calls.append(1)
        return real(frames) if len(calls) < 5 else [[] for _ in frames]

    monkeypatch.setattr(model, "find", only_first)
    key = add(client, video, touches="mark")
    run(client, key, (2.5, "left"), (5, "right"))
    state = wait(client, key)
    assert state["state"] == "done", state["message"]
    assert client.get(f"/api/analyses/{key}/results").json["poorly_seen"]


def test_bad_uploads_and_times_are_explained(client, video, tmp_path):
    for name, data, code in (("a.mp4", b"hello", 415), ("a.txt", video, 415), ("a.mp4", b"", 400)):
        answer = client.post("/api/analyses", query_string={"name": name}, data=data)
        assert (answer.status_code, bool(answer.json["error"])) == (code, True)
    assert list((tmp_path / "data").iterdir()) == []
    key = add(client, video, touches="mark")
    for touch in ((99, "left"), (3, "nobody"), ("nan", "left")):
        assert run(client, key, touch).status_code == 400


def test_deleting_removes_the_video(client, video, tmp_path, monkeypatch, model):
    real = model.find
    monkeypatch.setattr(model, "find", lambda frames: time.sleep(0.2) or real(frames))
    key = add(client, video, touches="mark")
    run(client, key, (3, "left"))
    time.sleep(0.5)
    assert client.delete(f"/api/analyses/{key}").status_code == 204
    time.sleep(1)
    assert not (tmp_path / "data" / key).exists()
    assert client.get(f"/api/analyses/{key}").status_code == 404


def test_other_websites_are_kept_out(client):
    attack = client.post("/api/analyses", headers={"Origin": "http://evil.example"})
    assert attack.status_code == 403
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/api/analyses/../../video").status_code == 404


def test_an_interrupted_analysis_can_be_started_again(tmp_path):
    library = Library(tmp_path)
    key = library.new_folder()
    library.add(key, name="bout", state="running")
    assert Library(tmp_path).get(key)["state"] == "stopped"


def test_the_example_can_be_read(client):
    results = client.get("/api/analyses/example/results").json
    assert len(results["touches"]) == len(results["tracks"]) == 23
