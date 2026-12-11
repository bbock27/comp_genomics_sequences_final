"""Do reads from a genome that is not in the index go to its nearest relatives?

    python -m experiments.held_out_reads          # 100 kb collections, about a minute
    python -m experiments.held_out_reads --full   # the 4.6 Mb collections, about 20 minutes
    python -m experiments.held_out_reads --plot   # only redraw the figures

Each of the 16 genomes of an ALF collection (0.1% and 1% divergence) is left
out in turn. The other 15 are indexed by both methods, and both assign 2,000
reads of the genome left out (150 bases, either strand), once without errors
and once with 1% errors.

The nearest relatives of the genome left out are the indexed genomes at the
smallest true distance, counted on ALF's alignments. The scores are described
in helpers.score_held_out.

Writes results/held_out_reads/held_out.tsv and held_out_<scale>.png, where
scale is small or full. A run keeps the rows of the other scale.
"""

import argparse

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pangenome.data.collection import load_truth, read_genomes

from .helpers import COLLECTIONS, COLORS, METHODS, held_out_rows, read_table, saved_rows, warm_up, write_table

OUT = "results/held_out_reads"
TABLE = OUT + "/held_out.tsv"
NUM_READS = 2000
GENOMES = 16
ERROR_RATES = [0.0, 0.01]


def run(scale):
    rows = [row for row in saved_rows(TABLE) if row["scale"] != scale]  # keep the other scale
    warm_up()
    for label, directory in COLLECTIONS[scale].items():
        genomes = read_genomes(directory, GENOMES)
        truth = load_truth(directory, GENOMES)
        for row in held_out_rows(genomes, truth, f"{scale}/{label}", ERROR_RATES, NUM_READS):
            rows.append({"scale": scale, "collection": label, **row})
        write_table(TABLE, rows)


def plot_groups(ax, table, column):
    """Draw one group per method and error rate, with a point for every genome
    left out and a bar at the mean."""
    ticks = []
    for rate in sorted(table["error_rate"].unique()):
        for method in METHODS:
            points = table[(table["method"] == method) & (table["error_rate"] == rate)]
            x = len(ticks)
            spread = np.linspace(-0.2, 0.2, len(points))
            ax.scatter(x + spread, points[column], color=COLORS[method], alpha=0.5, s=15)
            ax.plot([x - 0.3, x + 0.3], [points[column].mean()] * 2, color=COLORS[method], linewidth=2.5)
            ticks.append(f"{'BWT' if method == 'bwt' else 'de Bruijn'}\n{rate:.0%} errors")
    ax.set_xticks(range(len(ticks)), ticks, fontsize=8)
    ax.grid(axis="y", alpha=0.3)


def plot():
    table = read_table(TABLE)
    panels = [("spearman", "Rank correlation of read share with true distance"),
              ("reads_with_nearest", "Share of reads assigned to a nearest relative")]
    for scale in table["scale"].unique():
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey="row")
        for row, (column, title) in enumerate(panels):
            for col, label in enumerate(COLLECTIONS[scale]):
                mine = table[(table["scale"] == scale) & (table["collection"] == label)]
                plot_groups(axes[row][col], mine, column)
                axes[row][col].set_title(f"{title}\n{label}", fontsize=10)
        fig.suptitle(f"Each of {GENOMES} genomes left out in turn; one point per genome, bar = mean")
        fig.tight_layout()
        fig.savefig(f"{OUT}/held_out_{scale}.png", dpi=200)
        plt.close(fig)
        print(f"wrote {OUT}/held_out_{scale}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="run the 4.6 Mb collections instead of the 100 kb ones")
    parser.add_argument("--plot", action="store_true", help="only redraw the figures from the saved table")
    args = parser.parse_args()
    if not args.plot:
        run("full" if args.full else "small")
    plot()
