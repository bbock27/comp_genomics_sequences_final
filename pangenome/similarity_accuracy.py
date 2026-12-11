"""At what divergence does each similarity measure stop ranking pairs of genomes correctly?

    python pangenome/similarity_accuracy.py          # about 2 minutes, up to 2.2 GB
    python pangenome/similarity_accuracy.py --plot   # only redraw the figure

Compares the BWT run-count distance and the de Bruijn graph distance (k = 31)
with the true distance of every pair on 16 ALF genomes of 200 kb at eight
divergences and three seeds. 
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

TABLE = "pangenome/results/similarity_accuracy/accuracy.tsv"
FIGURE = "pangenome/results/similarity_accuracy/accuracy.png"
LENGTH = 200_000
GENOMES = 16
SEEDS = [447, 448, 449]
DIVERGENCES = [0.0001, 0.001, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5]

METHODS = ["bwt", "debruijn"]  # the order of the lines in the figure
NAMES = {"bwt": "BWT", "debruijn": f"de Bruijn graph (k = {debruijn.DEFAULT_K})"}
COLORS = {"bwt": "tab:blue", "debruijn": "tab:green"}


# The folder of an ALF simulation under data/alf_experiments/, simulated first if it is missing.
def alf_run(length, species, divergence, seed):
    out = Path("data/alf_experiments") / f"len{length}_n{species:03d}_d{divergence:g}_seed{seed}"
    if find_run(out) is None:
        from make_alf_genomes import make_genomes  # only needed when a simulation is missing
        print(f"simulating {out} with ALF ...", flush=True)
        make_genomes(length, species, divergence, seed, out)
    return out


def graph_distances(genomes):
    return debruijn.distances(debruijn.build_graph(genomes))


def bwt_distances(genomes):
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
