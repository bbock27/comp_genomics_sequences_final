"""How often does a read get the right set of genomes? The BWT index against the de Bruijn graph.

    python -m experiments.read_assignment          # 100 kb collections, about a minute
    python -m experiments.read_assignment --full   # the 4.6 Mb collections, needs about 8 GB
    python -m experiments.read_assignment --plot   # only redraw the figures

Both indexes are built on the first 2, 4, 8 and 16 genomes of each ALF
collection (0.1% and 1% divergence) and assign the same reads.

    bwt        a read goes to the genomes that share the most bases with it in
               exactly matching pieces of 20 bases or more
    debruijn   a read goes to the genomes that contain the most of its k-mers
               (k = 31)

Every point is 5,000 reads of 150 bases from either strand, with 0%, 1%, 2%
or 5% substitution errors. The true set of a read is every genome that
contains its error-free original. The scores are described in
helpers.assignment_rows.

Writes results/read_assignment/assignment.tsv and, for each scale (small or
full), methods_<scale>.png (the two methods at 16 genomes), bwt_<scale>.png
and debruijn_<scale>.png (one method as genomes are added). A run keeps the
rows of the other scale.
"""

import argparse

import matplotlib

matplotlib.use("Agg")

from pangenome.data.collection import read_genomes

from .helpers import (COLLECTIONS, COLORS, METHODS, NAMES, assignment_rows, plot_scores, read_table, saved_rows,
                      warm_up, write_table)

OUT = "results/read_assignment"
TABLE = OUT + "/assignment.tsv"
NUM_READS = 5000
SIZES = [2, 4, 8, 16]
ERROR_RATES = [0.0, 0.01, 0.02, 0.05]


def run(scale):
    rows = [row for row in saved_rows(TABLE) if row["scale"] != scale]  # keep the other scale
    warm_up()
    for label, directory in COLLECTIONS[scale].items():
        for size in SIZES:
            genomes = read_genomes(directory, size)
            for row in assignment_rows(genomes, f"{scale}/{label}", ERROR_RATES, NUM_READS):
                rows.append({"scale": scale, "collection": label, **row})
        write_table(TABLE, rows)


def plot_methods(table, scale):
    """The two methods on the same reads with 16 genomes in the index."""
    table = table[(table["scale"] == scale) & (table["genomes"] == SIZES[-1])]
    panels = []
    for label in COLLECTIONS[scale]:
        mine = table[table["collection"] == label]
        lines = [(NAMES[m], COLORS[m], mine[mine["method"] == m].sort_values("error_rate")) for m in METHODS]
        panels.append((label, "Substitution errors per base in the reads", [f"{rate:.0%}" for rate in ERROR_RATES], lines))
    plot_scores(f"{OUT}/methods_{scale}.png", panels)


def plot_sizes(table, scale, method):
    """One method as genomes are added, one line per error rate."""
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
