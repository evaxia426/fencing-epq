import subprocess
from pathlib import Path

import pytest

from fencing_analysis import cli, picker


def fake_window(monkeypatch, returncode, stdout="", stderr=""):
    monkeypatch.setattr(picker.sys, "platform", "darwin")
    result = subprocess.CompletedProcess([], returncode, stdout, stderr)
    monkeypatch.setattr(picker.subprocess, "run", lambda *args, **options: result)


def test_choosing_a_video_on_a_mac(monkeypatch):
    fake_window(monkeypatch, 0, "/Users/me/My videos/final bout.mp4\n")
    assert picker.choose_video() == Path("/Users/me/My videos/final bout.mp4")


def test_cancelling_and_failing_are_told_apart(monkeypatch):
    fake_window(monkeypatch, 1, stderr="execution error: User canceled. (-128)")
    with pytest.raises(ValueError, match="No video was chosen"):
        picker.choose_video()
    fake_window(monkeypatch, 1, stderr="something else")
    with pytest.raises(ValueError, match="No window could be opened"):
        picker.choose_video()


def test_corrected_touches_are_used_and_never_lost(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "choose_video", lambda: Path("/videos/bout.mp4"))
    cli.main(["touches", "--at", "0:10, 0:24"])
    saved = Path("results/bout/touches.csv")
    corrected = saved.read_text().replace("unknown", "left")
    saved.write_text(corrected)

    seen = []
    monkeypatch.setattr(cli, "cmd_analyse", lambda args: seen.append(cli.get_touches(args)))
    cli.main(["analyse", "--clips", "--touches"])
    assert seen[0].scorer.tolist() == ["left", "left"]

    cli.main(["touches", "--at", "0:10 right"])
    assert saved.with_name("touches_previous.csv").read_text() == corrected
