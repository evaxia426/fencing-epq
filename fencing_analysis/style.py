"""Colours and shapes shared by all graphs."""

import matplotlib

matplotlib.use("Agg")

# The colours of the scoring lights. Red and green are hard to tell apart for
# some people, so the fencers also have different lines and markers.
COLOURS = {"left": "#e34948", "right": "#008300"}
LINES = {"left": "-", "right": (0, (4, 1.5))}
MARKERS = {"left": "o", "right": "s"}
INK = "#1f1f1e"
MUTED = "#6b6a66"
GRID = "#e4e3df"


def clean(axis, grid: str = "both") -> None:
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.grid(axis=grid, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, colors=MUTED)
    axis.title.set_color(INK)
    axis.title.set_ha("left")
    axis.title.set_x(0)
