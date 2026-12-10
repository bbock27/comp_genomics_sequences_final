"""Accuracy stress test: where does each similarity measure stop working?

    python -m experiments.accuracy_stress run    # about 20 minutes on a laptop, then draws the figure
    python -m experiments.accuracy_stress plot   # redraw from saved results

On the standard collections both measures rank nearly every pair of genomes
correctly, so those collections cannot tell the methods apart. This experiment
makes the problem harder step by step: 16 genomes are simulated with ALF (see
experiments.alf_data) at root-to-leaf divergences from 0.01% to 50%, and at
each one both measures are scored against the true distance of every pair,
counted on ALF's true alignments (differing columns per site, indels
included).

Measures
    debruijn   1 - shared k-mers / all k-mers of the pair (k = 31), a k-mer and
               its reverse complement counted as one
    bwt        (r(A,B) - max(r(A), r(B))) / min(r(A), r(B)), r = runs in the BWT
               of the genomes and their reverse complements

Scores, per collection
    spearman   rank correlation between the measure and the true distance of
               the 120 pairs (1 = pairs ranked perfectly)
    nearest    genomes whose nearest neighbour by the measure is (one of) the
               truly nearest, out of 16

    at limit   pairs the measure can no longer tell apart from unrelated
               genomes: no shared k-mer (debruijn), or a distance of 1 or
               more (bwt)

Each divergence is simulated with several seeds; the figure draws every seed
as a faint point and the mean as the line. The figure shows spearman and the
share of pairs at the limit; nearest is reported in its footnote. Results already saved are kept: run
only measures what is missing.

Outputs in results/accuracy_stress_alf/: stress.tsv, accuracy_stress.png.
(archive/results/accuracy_stress_old_simulator/ holds the earlier run: old simulator, forward strand.)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pangenome.bwt.similarity import similarity
from pangenome.scoring import spearman
from pangenome.colored_debruijn.similarity import DEFAULT_K, similarity_debruijn

from .alf_data import alf_genomes, alf_truth
from .common import log, read_records, read_table, write_table
from .figures import (AQUA, BLUE, INK, INK2, MUTED, SURFACE, draw_line, legend, panel_title, percent, plain, pyplot,
                      save, style_axes)

OUT = Path("results/accuracy_stress_alf")
GENOME_LENGTH = 200_000
GENOMES = 16
SEEDS = [447, 448, 449]
DIVERGENCES = [0.0001, 0.001, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5]
COLUMNS = ["divergence", "seed", "median_true_distance", "method", "spearman", "nearest_right", "pairs_at_limit"]

TITLE = "How well each measure ranks pairs of genomes as they diverge"
METHODS = [("debruijn", AQUA, f"Colored de Bruijn graph (k = {DEFAULT_K})"), ("bwt", BLUE, "BWT run-count distance")]


def read_rows() -> list[dict]:
    return read_records(OUT / "stress.tsv")


def write_rows(rows: list[dict]) -> None:
    write_table(OUT / "stress.tsv", COLUMNS, rows)


def score(measure: np.ndarray, truth: np.ndarray) -> tuple[float, int]:
    """Spearman correlation over the pairs, and the number of genomes whose
    nearest neighbour by the measure is (one of) the truly nearest."""
    d = len(truth)
    iu = np.triu_indices(d, 1)
    values = measure[iu]
    # a measure that gives every pair the same value ranks nothing
    correlation = 0.0 if np.ptp(values) == 0 else spearman(values, truth[iu])
    m = measure.copy()
    t = truth.copy()
    np.fill_diagonal(m, np.inf)
    np.fill_diagonal(t, np.inf)
    best = m.argmin(axis=1)
    right = 0
    for a in range(d):
        if t[a, best[a]] <= t[a].min() * (1 + 1e-9):
            right += 1
    return correlation, right


def run() -> None:
    rows = read_rows()
    done = {(r["divergence"], r["seed"]) for r in rows}
    for divergence in DIVERGENCES:
        for seed in SEEDS:
            if (f"{divergence:g}", str(seed)) in done:
                continue
            genomes = alf_genomes(GENOME_LENGTH, GENOMES, divergence, seed)
            truth, _kind = alf_truth(GENOME_LENGTH, GENOMES, divergence, seed)
            iu = np.triu_indices(GENOMES, 1)
            jaccard = similarity_debruijn(genomes, DEFAULT_K, step="packed")["similarity"]
            distance = similarity(genomes)["distance"]
            # pairs the measure can no longer separate: no shared k-mer, or as many runs as unrelated genomes
            limits = {"debruijn": int(np.count_nonzero(jaccard[iu] == 0)),
                      "bwt": int(np.count_nonzero(distance[iu] >= 1))}
            for method, measure in (("debruijn", 1 - jaccard), ("bwt", distance)):
                correlation, right = score(measure, truth)
                rows.append({"divergence": f"{divergence:g}", "seed": seed,
                             "median_true_distance": f"{np.median(truth[iu]):.6g}", "method": method,
                             "spearman": f"{correlation:.6f}", "nearest_right": right,
                             "pairs_at_limit": limits[method]})
                log(f"divergence {divergence:<7g} seed {seed}  {method:9s} spearman {correlation:6.3f}  "
                    f"nearest {right:2d}/{GENOMES}  pairs at limit {limits[method]}")
            write_rows(rows)


def plot() -> None:
    from matplotlib.ticker import FuncFormatter

    plt = pyplot()
    table = read_table(OUT / "stress.tsv")
    divergences = sorted(table["divergence"].unique())
    seeds = table["seed"].unique()
    pairs = GENOMES * (GENOMES - 1) // 2
    simulations = len(table) // len(METHODS)
    perfect = int(((table["method"] == "bwt") & (table["nearest_right"] == GENOMES)).sum())
    worst = int(table["nearest_right"].min())
    positions = list(range(len(divergences)))  # evenly spaced: the divergences are not on a regular scale
    fig = plt.figure(figsize=(13, 6.4), facecolor=SURFACE)
    fig.text(0.05, 0.94, TITLE, fontsize=14, color=INK, fontweight="bold")
    fig.text(0.05, 0.03, f"{GENOMES} genomes of {GENOME_LENGTH // 1000} kb simulated with ALF on a random tree "
             f"(E. coli K-12 prefix), {len(seeds)} simulations per divergence: faint points are single simulations, "
             "lines their mean.\nScored against the true distance on ALF's alignments. Divergence is root to the "
             "deepest leaf.\n"
             f"Nearest neighbour right for all {GENOMES} genomes in {perfect} of {simulations} "
             f"simulations by BWT distance (worst over both measures: {worst}).", fontsize=8.5, color=MUTED)
    panels = [("spearman", 1.0, "Ranking all pairs", f"Spearman correlation with the true distance, {pairs} pairs "
               "(axis starts at 0.4)", plain, (0.4, 1.02), "lower left"),
              ("pairs_at_limit", float(pairs), "Pairs the measure can no longer separate", "Share of pairs with no "
               "shared k-mer, or a BWT distance of 1 or more", percent, (-0.02, 1.0), "upper left")]
    for i, (field, scale, title, subtitle, formatter, limits, where) in enumerate(panels):
        ax = fig.add_axes([0.07 + i * 0.48, 0.2, 0.4, 0.58])
        style_axes(ax)
        for method, color, label in METHODS:
            mine = table[table["method"] == method]
            for x, divergence in zip(positions, divergences):
                values = mine.loc[mine["divergence"] == divergence, field] / scale
                ax.scatter([x] * len(values), values, s=22, color=color, alpha=0.3, linewidths=0, zorder=2)
            means = (mine.groupby("divergence")[field].mean() / scale).reindex(divergences).tolist()
            draw_line(ax, positions, means, color, label)
        ax.set_xticks(positions, [percent(d) for d in divergences])
        ax.set_xlim(-0.4, len(positions) - 0.6)
        ax.set_ylim(*limits)
        ax.yaxis.set_major_formatter(FuncFormatter(formatter))
        ax.set_xlabel("Root-to-leaf divergence", labelpad=8, color=INK2)
        panel_title(ax, title, subtitle)
        legend(ax, where)
    save(fig, OUT / "accuracy_stress.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.accuracy_stress", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "plot"])
    args = parser.parse_args(argv)
    if args.command == "run":
        run()
    plot()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
