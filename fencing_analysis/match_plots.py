"""Graphs that sum up a whole match."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .motion import SIDES
from .style import COLOURS, GRID, INK, MARKERS, MUTED, clean

SCORER = "#2a78d6"  # not a fencer's colour, because the scorer changes between touches
MIN_TOUCHES = 3  # fewer than this can't show a typical speed


def share_interval(scored: int, touches: int) -> tuple[float, float]:
    """Return the 95% Wilson interval for a share: the range the true value may lie in."""
    z = 1.96
    share = scored / touches
    middle = (share + z**2 / (2 * touches)) / (1 + z**2 / touches)
    reach = z * np.sqrt(share * (1 - share) / touches + z**2 / (4 * touches**2))
    reach /= 1 + z**2 / touches
    return middle - reach, middle + reach


def heading(figure, title: str, subtitle: str) -> None:
    figure.suptitle(title, x=0.02, ha="left", fontsize=13, color=INK)
    figure.supxlabel(subtitle, x=0.02, ha="left", fontsize=9, color=MUTED)


def plot_speeds(summary: pd.DataFrame, output: Path) -> None:
    """Show both fencers' mean speeds for every touch, with who scored."""
    rows = np.arange(len(summary))
    height = 1.8 + 0.27 * len(summary)
    figure, axes = plt.subplots(
        1, 2, figsize=(9, height), sharey=True, sharex=True, layout="constrained"
    )
    for axis, part in zip(axes, ("hand", "foot"), strict=True):
        speeds = summary[[f"{side}_{part}_mean_speed" for side in SIDES]]
        axis.hlines(rows, speeds.min(axis=1), speeds.max(axis=1), color=GRID, linewidth=2)
        for side in SIDES:
            scored = summary.scorer.isin([side, "both"])
            face = np.where(scored, COLOURS[side], "white")
            axis.scatter(
                speeds[f"{side}_{part}_mean_speed"],
                rows,
                s=55,
                marker=MARKERS[side],
                c=face,
                edgecolors=COLOURS[side],
                linewidths=1.6,
                zorder=3,
            )
        axis.set_title(f"Mean {part} speed (body heights per second)", fontsize=10)
        clean(axis, "x")
    axes[0].set_xlim(left=0)  # both panels share the scale
    axes[0].set_yticks(rows, summary.touch)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Touch", color=MUTED)
    handles = [
        plt.Line2D([], [], linestyle="", marker=MARKERS[side], color=COLOURS[side], markersize=7.5)
        for side in SIDES
    ]
    figure.legend(
        handles,
        [f"{side} fencer" for side in SIDES],
        frameon=False,
        ncols=2,
        loc="outside upper right",
    )
    heading(
        figure,
        "Who was faster before each touch",
        "Filled: this fencer scored. Both filled: a double touch. Both hollow: scorer unknown.",
    )
    figure.savefig(output, dpi=150)
    plt.close(figure)


def plot_comparison(comparison: pd.DataFrame, output: Path) -> None:
    """Show how often being ahead on each measure went with scoring."""
    rows = np.arange(len(comparison))
    figure, axis = plt.subplots(figsize=(9, 1.6 + 0.42 * len(rows)), layout="constrained")
    for row, item in zip(rows, comparison.itertuples(), strict=True):
        if item.touches:
            low, high = share_interval(item.scored, item.touches)
            axis.hlines(row, 100 * low, 100 * high, color="#9ec5f4", linewidth=5)
            share = 100 * item.scored / item.touches
            axis.scatter(share, row, s=70, color=SCORER, edgecolors="white", zorder=3)
        label = f"{item.scored} of {item.touches}"
        axis.text(103, row, label, va="center", fontsize=9, color=INK)
    axis.axvline(50, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)), zorder=2)
    axis.text(
        50,
        -0.75,
        "50%: no link with scoring",
        ha="center",
        va="center",
        fontsize=9,
        color=MUTED,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
    )
    names = comparison.measure.str.capitalize()
    axis.set_yticks(rows, names)
    axis.set_ylim(len(rows) - 0.5, -1.1)
    axis.set_xlim(0, 100)
    axis.set_xticks(range(0, 101, 25), [f"{tick}%" for tick in range(0, 101, 25)])
    clean(axis, "x")
    axis.tick_params(axis="y", colors=INK)
    heading(
        figure,
        "How often the fencer who was ahead got the touch",
        "Single touches only. Bars show the 95% range: "
        "if one crosses the 50% line, it could just be chance.",
    )
    figure.savefig(output, dpi=150)
    plt.close(figure)


def average_speeds(measurements: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Return the median speed of scorers and opponents at each moment before a touch."""
    single = summary[summary.scorer.isin(SIDES)].set_index("touch").scorer
    chosen = measurements[measurements.touch.isin(single.index)].copy()
    chosen["role"] = np.where(chosen.fencer == chosen.touch.map(single), "scorer", "opponent")
    chosen["moment"] = chosen.seconds_to_touch.round(2)
    grouped = chosen.groupby(["part", "role", "moment"]).speed
    table = grouped.agg(["median", "count"]).reset_index()
    return table[table["count"] >= MIN_TOUCHES]


def plot_average(measurements: pd.DataFrame, summary: pd.DataFrame, output: Path) -> None:
    """Show the usual speed of the fencer who scored and the one who didn't."""
    table = average_speeds(measurements, summary)
    looks = {"scorer": (SCORER, "-"), "opponent": (MUTED, (0, (4, 1.5)))}
    figure, axes = plt.subplots(
        2, 1, figsize=(9, 6), sharex=True, sharey=True, layout="constrained"
    )
    for axis, part in zip(axes, ("hand", "foot"), strict=True):
        for role, (colour, line) in looks.items():
            rows = table[(table.part == part) & (table.role == role)]
            axis.plot(
                rows.moment,
                rows["median"],
                color=colour,
                linestyle=line,
                linewidth=2,
                label="Fencer who scored" if role == "scorer" else "Opponent",
            )
        axis.set_title(f"{part.capitalize()} speed (body heights per second)", fontsize=10)
        clean(axis)
    axes[0].set_ylim(bottom=0)  # both panels share the scale
    axes[0].legend(frameon=False, ncols=2, loc="upper left")
    axes[1].set_xlabel("Seconds before the touch", color=MUTED)
    singles = summary.scorer.isin(SIDES).sum()
    heading(
        figure,
        "Usual speed before a touch: scorer and opponent",
        f"The median of {singles} single touches at each moment.",
    )
    figure.savefig(output, dpi=150)
    plt.close(figure)


def plot_match(
    summary: pd.DataFrame, comparison: pd.DataFrame, measurements: pd.DataFrame, results: Path
) -> list[str]:
    """Draw every match graph the data allows, and return the names of the files."""
    speeds, chances, average = (
        results / f"match_{name}.png" for name in ("speeds", "comparison", "average")
    )
    plot_speeds(summary, speeds)
    drawn = [speeds]
    singles = summary.scorer.isin(SIDES).sum()
    if comparison.touches.sum():
        plot_comparison(comparison, chances)
        drawn.append(chances)
    if singles >= MIN_TOUCHES:
        plot_average(measurements, summary, average)
        drawn.append(average)
    for path in {speeds, chances, average} - set(drawn):
        path.unlink(missing_ok=True)  # left from an earlier run with other touches
    return [path.name for path in drawn]
