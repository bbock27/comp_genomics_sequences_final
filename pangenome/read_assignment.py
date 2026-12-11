"""Comparing how often does a read get the right set of genomes between BWT and debruijn?

    python pangenome/read_assignment.py          # 100 kb collections, a few minutes
    python pangenome/read_assignment.py --full   # the 4.6 Mb collections; the graph needs far more than 16 GB
    python pangenome/read_assignment.py --plot   # only redraw the figures

"""

import argparse
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import bwt
import debruijn
from data import load_collection, read_table, rng_for, sample_read_set, saved_rows, score_reads, write_table

OUT = "pangenome/results/read_assignment"
TABLE = OUT + "/assignment.tsv"

SEED = 447
READ_LENGTH = 150
NUM_READS = 5000
SIZES = [2, 4, 8, 16]
ERROR_RATES = [0.0, 0.01, 0.02, 0.05]
K = debruijn.DEFAULT_K

METHODS = ["bwt", "debruijn"]
NAMES = {"bwt": "BWT", "debruijn": f"de Bruijn graph (k = {K})"}
COLORS = {"bwt": "tab:blue", "debruijn": "tab:green"}

# The standard ALF collections, 16 genomes each, as scale -> {label: folder}.
# small is the first 100 kb of E. coli K-12, full is all 4.6 Mb.
COLLECTIONS = {
    "small": {"0.1% divergence": "data/alf_small/d0.001", "1% divergence": "data/alf_small/d0.01"},
    "full": {"0.1% divergence": "data/alf/d0.001", "1% divergence": "data/alf/d0.01"},
}

# the two scores that are drawn: (column of the table, heading of the plot)
SCORES = [("exact_set", "Assigned set equals the true set"),
          ("source_found", "Assigned set includes the source genome")]


# Build one method's index on the genomes, both strands: "bwt" or "debruijn".
def build_index(method, genomes):
    if method == "bwt":
        return bwt.build_index(genomes)
    return debruijn.build_graph(genomes, K)


# For each read, the sorted list of genomes this method's index assigns it to.
def assign_reads(method, index, reads):
    if method == "bwt":
        return bwt.assign(index, reads)
    return debruijn.assign(index, reads)


# Use the BWT index on a tiny input so numba compiles before anything is timed.
def warm_up():
    tiny = ["ACGTACGTTGCA" * 4, "ACGTTCGTTGCA" * 4]
    index = bwt.build_index(tiny)
    bwt.assign(index, tiny)
    bwt.distances(index)


# A ReadSet of num reads of READ_LENGTH bases, either strand. The same label,
# number of genomes and error rate give the same reads.
def sample_reads(genomes, error_rate, label, num):
    rng = rng_for(SEED, "read_assignment", label, len(genomes), error_rate)
    return sample_read_set(genomes, rng, num, READ_LENGTH, error_rate)


# One row per method and error rate. Every method gets the same reads.
#
# mean_true_set      mean number of genomes in the true set of a read
# exact_set          share of reads whose assigned set equals the true set
# source_found       share of reads whose assigned set includes their source genome
# precision, recall  as data.score_reads returns them
# unassigned         reads assigned to no genome
# build_seconds      building the index, timed once per method
# assign_seconds     assigning the reads of one error rate
def assignment_rows(genomes, label, error_rates, num_reads, methods=METHODS):
    reads_at = {}
    for error_rate in error_rates:
        reads_at[error_rate] = sample_reads(genomes, error_rate, label, num_reads)

    rows = []
    for method in methods:
        start = time.perf_counter()
        index = build_index(method, genomes)
        build_seconds = time.perf_counter() - start
        for error_rate in error_rates:
            reads = reads_at[error_rate]
            start = time.perf_counter()
            assigned = assign_reads(method, index, reads.sequences)
            assign_seconds = time.perf_counter() - start
            score = score_reads(reads.ids, assigned, reads.truth)
            true_set_sizes = [len(true_set) for _source, true_set in reads.truth.values()]
            row = {"method": method, "genomes": len(genomes), "bases": sum(len(g) for g in genomes),
                   "error_rate": error_rate, "reads": num_reads,
                   "mean_true_set": round(float(np.mean(true_set_sizes)), 3),
                   "exact_set": round(score["exact_set"] / num_reads, 4),
                   "source_found": round(score["source_found"] / num_reads, 4),
                   "precision": round(score["precision"], 4), "recall": round(score["recall"], 4),
                   "unassigned": num_reads - score["assigned"],
                   "build_seconds": round(build_seconds, 2), "assign_seconds": round(assign_seconds, 3)}
            print(f"{label}  {method:8s} {len(genomes):2d} genomes  errors {error_rate:.0%}  exact set "
                  f"{row['exact_set']}  source found {row['source_found']}", flush=True)
            rows.append(row)
        del index  # free it before the next method builds its own
    return rows


def run(scale):
    rows = [row for row in saved_rows(TABLE) if row["scale"] != scale]  # keep the other scale
    warm_up()
    for label, directory in COLLECTIONS[scale].items():
        for size in SIZES:
            genomes = load_collection(directory, size)
            for row in assignment_rows(genomes, f"{scale}/{label}", ERROR_RATES, NUM_READS):
                rows.append({"scale": scale, "collection": label, **row})
        write_table(TABLE, rows)


# A 2 x 2 figure, one row per score and one column per panel. A panel is
# (subtitle, x label, tick labels, lines); a line is (label, color or None,
# table rows in x order).
def plot_scores(path, panels, title=None):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey="row")
    for row, (score, heading) in enumerate(SCORES):
        for col, (subtitle, xlabel, ticks, lines) in enumerate(panels):
            ax = axes[row][col]
            for label, color, points in lines:
                ax.plot(range(len(points)), points[score] * 100, marker="o", color=color, label=label)
            ax.set_xticks(range(len(ticks)), ticks)
            ax.set_title(f"{heading}\n{subtitle}", fontsize=10)
            ax.grid(alpha=0.3)
            if row == 1:
                ax.set_xlabel(xlabel)
            if col == 0:
                ax.set_ylabel("Reads (%)")
    axes[0][0].legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"wrote {path}")


# The two methods on the same reads with 16 genomes in the index.
def plot_methods(table, scale):
    table = table[(table["scale"] == scale) & (table["genomes"] == SIZES[-1])]
    panels = []
    for label in COLLECTIONS[scale]:
        mine = table[table["collection"] == label]
        lines = [(NAMES[m], COLORS[m], mine[mine["method"] == m].sort_values("error_rate")) for m in METHODS]
        panels.append((label, "Substitution errors per base in the reads", [f"{rate:.0%}" for rate in ERROR_RATES], lines))
    plot_scores(f"{OUT}/methods_{scale}.png", panels)


# One method as genomes are added, one line per error rate.
def plot_sizes(table, scale, method):
    table = table[(table["scale"] == scale) & (table["method"] == method)]
    panels = []
    for label in COLLECTIONS[scale]:
        mine = table[table["collection"] == label]
        lines = [(f"{rate:.0%} errors", None, mine[mine["error_rate"] == rate].sort_values("genomes"))
                 for rate in ERROR_RATES]
        panels.append((label, "Genomes in the index", SIZES, lines))
    plot_scores(f"{OUT}/{method}_{scale}.png", panels, NAMES[method])


def plot():
    table = read_table(TABLE)
    for scale in table["scale"].unique():
        plot_methods(table, scale)
        for method in METHODS:
            plot_sizes(table, scale, method)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="run the 4.6 Mb collections instead of the 100 kb ones")
    parser.add_argument("--plot", action="store_true", help="only redraw the figures from the saved table")
    args = parser.parse_args()
    if not args.plot:
        run("full" if args.full else "small")
    plot()
