"""The figures of experiments.debruijn_colored, drawn from its saved tables.

    python -m experiments.debruijn_colored plot
"""

from __future__ import annotations

import pandas as pd

from pangenome.colored_debruijn.similarity import DEFAULT_K
from pangenome.scoring import spearman

from . import debruijn_colored as measured
from .common import log, read_table
from .debruijn_colored import CONTROL, FULL, HIGH, LOW, SMALL, truth_kind
from .figures import (AQUA, AXIS, BLUE, INK, INK2, MUTED, ORANGE, SURFACE, draw_line, format_bytes, format_count,
                      format_seconds, legend, new_figure, panel_title, percent, plain, pyplot, save, style_axes)

# One colour per method in every figure, matching the BWT figures (blue there
# is the single-BWT method too).
DEBRUIJN, NAIVE_BWT, SAIS_BWT = AQUA, ORANGE, BLUE
ALL_METHODS = {"debruijn": (DEBRUIJN, "Colored de Bruijn graph"),
               "naive_bwt": (NAIVE_BWT, "Naive pairwise BWTs"),
               "sais_bwt": (SAIS_BWT, "Single BWT (SA-IS)")}
# The methods drawn in the figures. The SA-IS BWT is measured and saved by
# run and full, but left out of the figures; add "sais_bwt" here to show it.
PLOTTED = ["debruijn", "naive_bwt"]
METHODS = {m: ALL_METHODS[m] for m in PLOTTED}
SHORT = {"debruijn": "de Bruijn", "naive_bwt": "naive BWT", "sais_bwt": "SA-IS BWT"}
BRIEF = {"debruijn": "de Bruijn", "naive_bwt": "naive", "sais_bwt": "SA-IS"}
COLLECTION_NAMES = {LOW: "0.1% root-to-leaf divergence", HIGH: "1% root-to-leaf divergence",
                    CONTROL: "Unrelated random genomes"}


def plot_k_sweep(plt, FuncFormatter, NullFormatter, LogLocator) -> None:
    table = read_table(measured.OUT / "k_sweep.tsv")
    fig = new_figure(plt, 14, 6.2, "Colored de Bruijn graph: choosing k",
                     f"16 ALF genomes of 100 kb ({SMALL[LOW]}, {SMALL[HIGH]}); the graph reads forward strands only. A branching node has edges to more than "
                     "one next k-mer.\nAccuracy = rank correlation (Spearman) between similarity and the true "
                     "distance of the 120 pairs, sign flipped so 1 is perfect.")
    panels = [("nodes", "Nodes (distinct k-mers)", "small k: every possible k-mer occurs, so the graph is full",
               format_count, True),
              ("branching_nodes", "Branching nodes", "fall as k passes the length of chance repeats", format_count,
               True),
              ("spearman", "Accuracy of the similarity", "poor until k-mers are long enough to be unique", plain,
               False)]
    series = [(HIGH, ORANGE), (LOW, BLUE)]
    for i, (field, title, subtitle, formatter, log_scale) in enumerate(panels):
        ax = fig.add_axes([0.06 + i * 0.32, 0.2, 0.26, 0.56])
        style_axes(ax)
        for name, color in series:
            mine = table[table["collection"] == name]
            xs = mine["k"].tolist()
            ys = mine[field].astype(float).tolist()
            if log_scale:
                ys = [max(y, 0.5) for y in ys]  # zero cannot be drawn on a log axis
            draw_line(ax, xs, ys, color, COLLECTION_NAMES[name])
        if log_scale:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.minorticks_off()
        else:
            ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(FuncFormatter(formatter))
        ax.set_xticks([7, 15, 21, 31, 41, 51, 63])
        ax.set_xlabel("k", labelpad=8, color=INK2)
        panel_title(ax, title, subtitle)
        if i == 0:
            legend(ax, "lower right")
    save(fig, measured.OUT / "1_k_sweep.png")


def plot_spectrum(plt, FuncFormatter) -> None:
    table = read_table(measured.OUT / "color_spectrum.tsv")
    fig = new_figure(plt, 12.5, 6.2, "Colored de Bruijn graph: how widely each k-mer is shared",
                     f"k = {DEFAULT_K}. 16 genomes of 100 kb ({SMALL}). Each bar is the share of the graph's nodes whose "
                     "color set has that many genomes.\nThe tree shows through: a mutation on a branch makes new k-mers in the "
                     "1, 2, 4 or 8 genomes below it and leaves the old ones in the other 15, 14, 12 or 8.")
    for i, name in enumerate((LOW, HIGH)):
        mine = table[table["collection"] == name]
        xs = mine["genomes_sharing"].tolist()
        counts = mine["kmers"].tolist()
        total = sum(counts)
        ax = fig.add_axes([0.07 + i * 0.49, 0.2, 0.4, 0.56])
        style_axes(ax)
        ax.bar(xs, [c / total for c in counts], width=0.72, color=DEBRUIJN, zorder=3)
        ax.set_xticks(xs)
        ax.set_xlim(0.3, len(xs) + 0.7)
        ax.yaxis.set_major_formatter(FuncFormatter(percent))
        ax.set_xlabel("Genomes that contain the k-mer", labelpad=8, color=INK2)
        if i == 0:
            ax.set_ylabel("Share of nodes", labelpad=8, color=INK2)
        panel_title(ax, COLLECTION_NAMES[name], f"{total:,} nodes: {counts[-1] / total:.0%} in all 16 genomes, "
                    f"{counts[0] / total:.0%} in only one")
    save(fig, measured.OUT / "2_color_spectrum.png")


def plot_growth(plt) -> None:
    table = read_table(measured.OUT / "growth.tsv")
    fig = new_figure(plt, 14, 6.2, "Index size as genomes are added: graph nodes against BWT runs",
                     f"16 genomes of 100 kb, added one at a time (ALF collections; random genomes for the control). Nodes for "
                     f"k = {DEFAULT_K}; runs counted in the both-strand BWT of the first j genomes. Both divided by their value for one genome.\nThe dashed line "
                     "is the total length of the genomes on the same scale.")
    for i, name in enumerate((LOW, HIGH, CONTROL)):
        mine = table[table["collection"] == name]
        xs = mine["genomes"].tolist()
        nodes, runs, bases = [(mine[field] / mine[field].iloc[0]).tolist() for field in ("nodes", "runs", "bases")]
        ax = fig.add_axes([0.06 + i * 0.32, 0.2, 0.25, 0.56])
        style_axes(ax)
        ax.plot(xs, bases, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=2, label="Total length")
        draw_line(ax, xs, nodes, DEBRUIJN, "de Bruijn graph nodes", 5)
        draw_line(ax, xs, runs, NAIVE_BWT, "BWT runs", 5)
        ax.set_xticks([1, 4, 8, 12, 16])
        ax.set_xlim(0.4, 16.6)
        ax.set_ylim(0, 17)
        ax.set_xlabel("Genomes in the collection", labelpad=8, color=INK2)
        if i == 0:
            ax.set_ylabel("Relative to one genome", labelpad=8, color=INK2)
            ax.legend(loc="upper left", bbox_to_anchor=(0, 0.93), frameon=False, fontsize=9.5, labelcolor=INK2,
                      handlelength=2.2)
        panel_title(ax, COLLECTION_NAMES[name], f"at 16 genomes: nodes {nodes[-1]:.1f}×, runs {runs[-1]:.1f}×")
    save(fig, measured.OUT / "3_growth_vs_bwt.png")


def accuracy_source() -> tuple[pd.DataFrame, str]:
    """The full-size pairs when the full run has been done, otherwise the
    small collection with the same divergence."""
    path = measured.OUT / "accuracy_full.tsv"
    if path.exists():
        return read_table(path), f"16 genomes of 4.6 Mb ({FULL})"
    table = read_table(measured.OUT / "accuracy.tsv")
    return table[table["collection"] == HIGH], f"16 genomes of 100 kb ({SMALL[HIGH]})"


def plot_accuracy(plt, FuncFormatter) -> None:
    rows, source = accuracy_source()
    truth = rows["true_distance"].to_numpy(dtype=float)
    debruijn = rows["debruijn_similarity"].to_numpy(dtype=float)
    bwt = rows["bwt_distance"].to_numpy(dtype=float)
    fig = new_figure(plt, 14, 6.2, "Both indexes rank pairs of genomes by their true distance",
                     f"One point per pair, {len(rows)} pairs: {source}. True distance = "
                     f"{truth_kind(FULL if 'Mb' in source else SMALL[HIGH])}.\nde Bruijn similarity = shared {DEFAULT_K}-mers / all {DEFAULT_K}-mers of "
                     "the pair. BWT distance = (r(A,B) - max(r(A), r(B))) / min(r(A), r(B)), r = runs in the BWT.")
    panels = [(truth, debruijn, DEBRUIJN, "True distance", "de Bruijn similarity", percent, "de Bruijn graph",
               f"Spearman {spearman(truth, debruijn):.3f} (similarity falls as distance grows)"),
              (truth, bwt, NAIVE_BWT, "True distance", "BWT distance", percent, "Naive pairwise BWTs",
               f"Spearman {spearman(truth, bwt):.3f}"),
              (bwt, debruijn, INK2, "BWT distance", "de Bruijn similarity", plain, "Measure against measure",
               f"Spearman {spearman(bwt, debruijn):.3f}")]
    for i, (xs, ys, color, xlabel, ylabel, xformat, title, subtitle) in enumerate(panels):
        ax = fig.add_axes([0.06 + i * 0.32, 0.2, 0.25, 0.56])
        style_axes(ax)
        ax.scatter(xs, ys, s=40, color=color, edgecolors=SURFACE, linewidths=1.1, zorder=3)
        ax.set_xlim(0, xs.max() * 1.06)
        ax.set_ylim(0, 1.0 if ylabel.startswith("de Bruijn") else ys.max() * 1.08)
        ax.xaxis.set_major_formatter(FuncFormatter(xformat))
        ax.yaxis.set_major_formatter(FuncFormatter(plain))
        ax.set_xlabel(xlabel, labelpad=8, color=INK2)
        ax.set_ylabel(ylabel, labelpad=8, color=INK2)
        panel_title(ax, title, subtitle)
    save(fig, measured.OUT / "4_accuracy_vs_bwt.png")


def plot_scaling(plt, FuncFormatter, NullFormatter) -> None:
    table = read_table(measured.OUT / "scaling.tsv")
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8), facecolor=SURFACE, sharey="row")
    sweeps = [("size", "genome_length", "Genome length (bases), 8 genomes", "at 800k bases"),
              ("count", "num_genomes", "Number of genomes, 100 kb each", "at 32 genomes"),
              ("variety", None, "Divergence between genomes, 8 genomes of 400 kb", "for unrelated genomes")]
    fields = [("seconds", "Time", format_seconds), ("peak_bytes", "Peak working memory", format_bytes)]
    for r, (field, ylabel, yformat) in enumerate(fields):
        for c, (sweep, xfield, xlabel, where) in enumerate(sweeps):
            ax = axes[r][c]
            style_axes(ax)
            last = {}
            for method, (color, name) in METHODS.items():
                mine = table[(table["sweep"] == sweep) & (table["method"] == method)]
                if mine.empty:
                    continue
                xs = mine[xfield].astype(float).tolist() if xfield else list(range(len(mine)))
                ys = mine[field].astype(float).tolist()
                draw_line(ax, xs, ys, color, name)
                last[method] = ys[-1]
                labels = mine["label"].astype(str).tolist()
            ax.set_yscale("log")
            if xfield:
                ax.set_xscale("log", base=2)
                ax.set_xticks(xs)
                ax.xaxis.set_major_formatter(FuncFormatter(format_count))
                ax.xaxis.set_minor_formatter(NullFormatter())
            else:
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels)
                ax.set_xlim(-0.4, len(labels) - 0.6)
            ax.minorticks_off()
            ax.yaxis.set_major_formatter(FuncFormatter(yformat))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if r == 1:
                ax.set_xlabel(xlabel, labelpad=8)
            if c == 0:
                ax.set_ylabel(ylabel, labelpad=8)
            parts = [f"{BRIEF[m]} {yformat(float(f'{last[m]:.2g}'))}" for m in METHODS if m in last]
            ax.text(0, 1.03, " · ".join(parts), transform=ax.transAxes, ha="left", va="bottom", fontsize=9, color=INK2)
            ax.margins(y=0.1)
    for c, title in enumerate(["Growing the genomes", "Adding genomes", "Making genomes more different"]):
        axes[0][c].set_title(title, loc="left", fontsize=11.5, color=INK, pad=24, fontweight="bold")
    handles = [plt.Line2D([0], [0], color=color, linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE,
                          markeredgewidth=1.3, label=name) for color, name in METHODS.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.052, 0.95), ncol=len(METHODS), frameon=False, fontsize=10,
               labelcolor=INK2, handlelength=2.2, columnspacing=2.5)
    fig.suptitle("Pairwise genome similarity: cost of the colored de Bruijn graph and the naive BWT method", x=0.06,
                 y=0.985, ha="left", fontsize=14, color=INK, fontweight="bold")
    fig.text(0.06, 0.012, f"Both axes are logarithmic except the divergence axis. k = {DEFAULT_K}. Working memory "
             "excludes the genome text. One run per point; genomes simulated with ALF from E. coli K-12.\nThe line above "
             "each panel gives the values at its rightmost point. The graph is "
             "plain Python dictionaries of strings; the BWT is numpy arrays.", fontsize=8.5, color=MUTED)
    fig.subplots_adjust(left=0.1, right=0.975, top=0.835, bottom=0.125, wspace=0.09, hspace=0.24)
    save(fig, measured.OUT / "5_scaling_vs_bwt.png")


def plot_full_scale(plt) -> None:
    path = measured.OUT / "full_scale.tsv"
    if not path.exists():
        log("no full_scale.tsv yet: skipping the full-size figure (python -m experiments.debruijn_colored full)")
        return
    rows = read_table(path).set_index("method")
    names = [m for m in METHODS if m in rows.index]
    first = rows.loc[names[0]]
    seconds = {m: float(rows.loc[m, "seconds"]) for m in names}
    memory = {m: float(rows.loc[m, "peak_rss_bytes"]) for m in names}
    fig = new_figure(plt, 12.5, 5.6, "Full size: time and memory of each method",
                     f"All 120 pairwise similarities of {first['genomes']} genomes, {int(first['bases']) / 1e6:.0f} "
                     f"million bases ({first['collection']}). Host {first['host']}, one core, one run each.\nMemory is "
                     f"the peak of the whole process. k = {DEFAULT_K}. The graph is plain Python dictionaries of "
                     "strings; the BWT is numpy arrays.")
    panels = [(seconds, "Time", "{:.0f} s"), (memory, "Peak memory", "{:.1f} GB")]
    for i, (values, title, pattern) in enumerate(panels):
        ax = fig.add_axes([0.3 + i * 0.37, 0.24, 0.25, 0.5])
        ax.set_facecolor(SURFACE)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(AXIS)
        ax.tick_params(length=0)
        top = max(values.values())
        for y, method in enumerate(names):
            value = values[method]
            ax.barh([y], [value], height=0.56, color=METHODS[method][0], zorder=3)
            shown = value / 1e9 if title == "Peak memory" else value
            ax.text(value + top * 0.02, y, pattern.format(shown), va="center", fontsize=10.5, color=INK)
        ax.set_xlim(0, top * 1.3)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_xticks([])
        ax.set_yticks(range(len(names)), [METHODS[m][1] for m in names] if i == 0 else [""] * len(names),
                      fontsize=10.5, color=INK2)
        ordered = sorted(values.values())
        ax.set_title(title, loc="left", fontsize=12, color=INK, pad=26, fontweight="bold")
        winner = SHORT[min(values, key=values.get)]
        ax.text(0, 1.04, f"{winner} lowest, {ordered[1] / ordered[0]:.1f}× below the next", transform=ax.transAxes,
                fontsize=10, color=INK2)
    save(fig, measured.OUT / "6_full_scale_vs_bwt.png")


def plot() -> None:
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    plt = pyplot()
    plot_k_sweep(plt, FuncFormatter, NullFormatter, LogLocator)
    plot_spectrum(plt, FuncFormatter)
    plot_growth(plt)
    plot_accuracy(plt, FuncFormatter)
    plot_scaling(plt, FuncFormatter, NullFormatter)
    plot_full_scale(plt)


