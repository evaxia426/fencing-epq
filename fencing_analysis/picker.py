"""A window for choosing a video, so that its path doesn't have to be typed."""

import subprocess
import sys
from pathlib import Path

MAC_SCRIPT = (
    "activate",
    'POSIX path of (choose file with prompt "Choose a fencing video" of type {"public.movie"})',
)
NO_WINDOW = "No window could be opened. Type the path of the video after the command instead"


def choose_video() -> Path:
    """Open a file window and return the chosen video."""
    # The Mac's own window works even if Python was installed without tkinter.
    chosen = choose_on_mac() if sys.platform == "darwin" else choose_with_tkinter()
    if not chosen:
        raise ValueError("No video was chosen")
    return Path(chosen)


def choose_on_mac() -> str:
    command = ["osascript"]
    for line in MAC_SCRIPT:
        command += ["-e", line]
    result = subprocess.run(command, capture_output=True, text=True)
    cancelled = "-128" in result.stderr
    if result.returncode and not cancelled:
        raise ValueError(f"{NO_WINDOW} ({result.stderr.strip()})")
    return result.stdout.strip()


def choose_with_tkinter() -> str:
    try:
        import tkinter
        from tkinter import filedialog
    except ImportError:
        raise ValueError(NO_WINDOW) from None
    try:
        window = tkinter.Tk()
    except tkinter.TclError as error:
        raise ValueError(f"{NO_WINDOW} ({error})") from None
    window.withdraw()
    chosen = filedialog.askopenfilename(
        title="Choose a fencing video",
        filetypes=[("Videos", "*.mp4 *.mov *.m4v *.avi *.mkv"), ("All files", "*")],
    )
    window.destroy()
    return chosen or ""
