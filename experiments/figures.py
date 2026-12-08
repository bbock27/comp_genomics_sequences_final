"""The look every figure of the experiments shares: colours, axes, labels."""

from __future__ import annotations

from pathlib import Path

from .common import log

SURFACE = "#fcfcfb"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"


def pyplot():
    """matplotlib.pyplot, drawing to files, with the shared text and axis colours."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS,
                         "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                         "xtick.labelcolor": INK2, "ytick.labelcolor": INK2})
    return plt


def format_count(value: float, _pos: object = None) -> str:
    if value >= 1e6:
        return f"{value / 1e6:g}M"
    if value >= 1e3:
        return f"{value / 1e3:g}k"
    return f"{value:g}"


def format_seconds(value: float, _pos: object = None) -> str:
    if value >= 600:
        return f"{value / 60:g} min"
    return f"{value:g} s"


def format_bytes(value: float, _pos: object = None) -> str:
    if value >= 1e9:
        return f"{value / 1e9:g} GB"
    return f"{value / 1e6:g} MB"


def percent(value: float, _pos: object = None) -> str:
    return f"{value * 100:g}%"


def plain(value: float, _pos: object = None) -> str:
    return f"{value:g}"


def new_figure(plt, width: float, height: float, title: str, footnote: str):
    fig = plt.figure(figsize=(width, height), facecolor=SURFACE)
    fig.suptitle(title, x=0.05, y=0.965, ha="left", fontsize=15, color=INK, fontweight="bold")
    fig.text(0.05, 0.022, footnote, fontsize=8.5, color=MUTED)
    return fig


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", which="major", color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, which="both")


def panel_title(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=26, fontweight="bold")
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=10, color=INK2)


def draw_line(ax, xs, ys, color: str, label: str, size: float = 6) -> None:
    ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=size, markeredgecolor=SURFACE,
            markeredgewidth=1.3, solid_capstyle="round", solid_joinstyle="round", zorder=3, label=label)


def legend(ax, where: str) -> None:
    ax.legend(loc=where, frameon=False, fontsize=9.5, labelcolor=INK2, handlelength=2.2)


def save(fig, path: Path, dpi: int = 200) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=SURFACE)
    log(f"wrote {path}")
