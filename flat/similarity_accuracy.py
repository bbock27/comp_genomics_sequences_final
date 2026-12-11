"""At what divergence does each similarity measure stop ranking pairs of genomes correctly?

    python flat/similarity_accuracy.py          # about 2 minutes, up to 2.2 GB
    python flat/similarity_accuracy.py --plot   # only redraw the figure

16 genomes of 200 kb, simulated with ALF at eight root-to-leaf divergences
from 0.01% to 50%, with three seeds each. The simulations are kept under
data/alf_experiments/ and a missing one is simulated first. Both measures are
compared with the true distance of every pair, counted on ALF's true
alignments.

    debruijn   1 - shared k-mers / all k-mers of the pair (k = 31)
    bwt        (r(A,B) - max(r(A), r(B))) / min(r(A), r(B)), r = runs in the BWT

Writes flat/results/similarity_accuracy/accuracy.tsv, one row per divergence,
seed and method, and accuracy.png.

    median_true_distance   median true distance of the 120 pairs
    spearman               rank correlation between the measure and the true
                           distance of the 120 pairs
    nearest_right          genomes whose nearest neighbour by the measure is
                           one of the truly nearest, out of 16
    pairs_at_limit         pairs with a distance of 1 or more, which the
                           measure cannot tell from unrelated genomes
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import bwt
import debruijn
from data import agreement, find_run, load_collection, read_table, true_distances, write_table

TABLE = "flat/results/similarity_accuracy/accuracy.tsv"
FIGURE = "flat/results/similarity_accuracy/accuracy.png"
LENGTH = 200_000
GENOMES = 16
SEEDS = [447, 448, 449]
DIVERGENCES = [0.0001, 0.001, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5]

METHODS = ["bwt", "debruijn"]  # the order of the lines in the figure
NAMES = {"bwt": "BWT", "debruijn": f"de Bruijn graph (k = {debruijn.DEFAULT_K})"}
COLORS = {"bwt": "tab:blue", "debruijn": "tab:green"}


def alf_run(length, species, divergence, seed):
    """The folder of an ALF simulation: the first length bases of E. coli K-12
    evolved into species genomes on a random tree whose deepest leaf is
    divergence substitutions per site from the root. It is simulated the first
    time it is asked for and kept under data/alf_experiments/."""
    out = Path("data/alf_experiments") / f"len{length}_n{species:03d}_d{divergence:g}_seed{seed}"
    if find_run(out) is None:
        from make_alf_genomes import make_genomes  # only needed when a simulation is missing
        print(f"simulating {out} with ALF ...", flush=True)
        make_genomes(length, species, divergence, seed, out)
    return out


def graph_distances(genomes):
    """The graph's distance of every pair (both strands, k = 31)."""
    return debruijn.distances(debruijn.build_graph(genomes))


def bwt_distances(genomes):
    """The run-count distance of every pair (both strands)."""
    return bwt.distances(bwt.build_index(genomes))


def run():
    rows = []
    pairs = np.triu_indices(GENOMES, 1)
    for divergence in DIVERGENCES:
        for seed in SEEDS:
            directory = alf_run(LENGTH, GENOMES, divergence, seed)
            genomes = load_collection(directory)
            truth = true_distances(directory, GENOMES)
            # the graph is gone before the BWT is built, so their memory does not add up
            for method, compute in [("debruijn", graph_distances), ("bwt", bwt_distances)]:
                distance = compute(genomes)
                correlation, nearest_right = agreement(distance, truth)
                at_limit = int(np.count_nonzero(distance[pairs] >= 1))
                rows.append({"divergence": divergence, "seed": seed,
                             "median_true_distance": float(np.median(truth[pairs])), "method": method,
                             "spearman": round(correlation, 6), "nearest_right": nearest_right,
                             "pairs_at_limit": at_limit})
                print(f"divergence {divergence:g}  seed {seed}  {method:8s}  Spearman {correlation:.3f}  "
                      f"nearest {nearest_right}/{GENOMES}  at limit {at_limit}", flush=True)
        write_table(TABLE, rows)


def plot():
    table = read_table(TABLE)
    divergences = sorted(table["divergence"].unique())
    positions = list(range(len(divergences)))  # evenly spaced, because the divergences are not on a regular scale
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    panels = [("spearman", "Spearman correlation with the true distance"),
              ("pairs_at_limit", "Pairs the measure cannot separate (of 120)")]
    for ax, (column, title) in zip(axes, panels):
        for method in METHODS:
            mine = table[table["method"] == method]
            # every simulation as a faint point, their mean as the line
            ax.scatter([divergences.index(d) for d in mine["divergence"]], mine[column], color=COLORS[method],
                       alpha=0.3, s=15)
            ax.plot(positions, mine.groupby("divergence")[column].mean(), marker="o", color=COLORS[method],
                    label=NAMES[method])
        ax.set_xticks(positions, [f"{d * 100:g}%" for d in divergences])
        ax.set_xlabel("Root-to-leaf divergence")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=200)
    plt.close(fig)
    print("wrote", FIGURE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true", help="only redraw the figure from the saved table")
    args = parser.parse_args()
    if not args.plot:
        run()
    plot()
