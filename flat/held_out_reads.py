"""Do reads from a genome that is not in the index go to its nearest relatives?

    python flat/held_out_reads.py          # 100 kb collections, a few minutes
    python flat/held_out_reads.py --full   # the 4.6 Mb collections; the graph needs far more than 16 GB
    python flat/held_out_reads.py --plot   # only redraw the figures

Each of the 16 genomes of an ALF collection (0.1% and 1% divergence) is left
out in turn. The other 15 are indexed by both methods (the BWT index and the
de Bruijn graph, built as in read_assignment.py), and both assign 2,000 reads
of the genome left out (150 bases, either strand), once without errors and
once with 1% errors.

The nearest relatives of the genome left out are the indexed genomes at the
smallest true distance, counted on ALF's alignments. The scores are described
in score_held_out.

Writes flat/results/held_out_reads/held_out.tsv and held_out_<scale>.png,
where scale is small or full. A run keeps the rows of the other scale.
"""

import argparse

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import (cut_reads, genome_name, load_collection, read_table, rng_for, saved_rows, spearman, true_distances,
                  write_table)
from read_assignment import COLLECTIONS, COLORS, METHODS, READ_LENGTH, SEED, assign_reads, build_index, warm_up

OUT = "flat/results/held_out_reads"
TABLE = OUT + "/held_out.tsv"
NUM_READS = 2000
GENOMES = 16
ERROR_RATES = [0.0, 0.01]


# ============================================================ the experiment

def reads_of_genome(genome, error_rate, label, num):
    """num reads of 150 bases from uniformly chosen positions of one genome,
    either strand, with substitution errors. Returns only the sequences. The
    same label and error rate give the same reads."""
    rng = rng_for(SEED, "held_out_reads", label, error_rate)
    return cut_reads([genome], rng, num, READ_LENGTH, error_rate)[0]


def score_held_out(assigned, distance):
    """Scores for one genome left out of the index. assigned[r] is the list of
    indexed genomes read r went to, distance[i] the reference distance from
    the genome left out to indexed genome i.

    A read counts 1 for the genome it is assigned to, split evenly when it is
    assigned to several. That gives every indexed genome a share of the reads.

    nearest              the indexed genomes at the smallest distance
    top, top_is_nearest  the genome with the largest share, and whether it is a nearest one
    spearman             rank correlation between shares and distances, sign flipped
                         so 1 means reads go to genomes in order of closeness
    reads_with_nearest   share of reads whose assigned set includes a nearest genome
    mean_set_size        genomes per assigned read
    unassigned           reads assigned to no genome
    """
    nearest = set(np.nonzero(distance <= distance.min() * (1 + 1e-9))[0].tolist())
    share = np.zeros(len(distance))
    with_nearest = 0
    total_size = 0
    assigned_reads = 0
    for genomes in assigned:
        if not genomes:
            continue
        assigned_reads += 1
        total_size += len(genomes)
        if nearest & set(genomes):
            with_nearest += 1
        share[genomes] += 1 / len(genomes)
    top = int(share.argmax())
    if share.max() == share.min() or distance.max() == distance.min():
        correlation = 0.0  # nothing to rank
    else:
        correlation = -spearman(share, distance)
    return {"nearest": sorted(nearest), "top": top, "top_is_nearest": bool(share[top] > 0 and top in nearest),
            "spearman": correlation, "reads_with_nearest": with_nearest / len(assigned),
            "mean_set_size": total_size / max(assigned_reads, 1), "unassigned": len(assigned) - assigned_reads}


def held_out_rows(genomes, distance, label, error_rates, num_reads, methods=METHODS):
    """Leave each genome out in turn, index the others, and assign reads of the
    one left out to them. distance is the reference distance matrix of all the
    genomes. One row per genome left out, method and error rate, with the
    scores of score_held_out. Every method gets the same reads."""
    rows = []
    for held_out in range(len(genomes)):
        others = [g for g in range(len(genomes)) if g != held_out]
        name = genome_name(held_out)
        for method in methods:
            index = build_index(method, [genomes[g] for g in others])
            for error_rate in error_rates:
                reads = reads_of_genome(genomes[held_out], error_rate, f"{label}/{name}", num_reads)
                # the index numbers its genomes 0..d-2; others[i] is the real number of genome i
                score = score_held_out(assign_reads(method, index, reads), distance[held_out, others])
                row = {"method": method, "error_rate": error_rate, "held_out": name,
                       "nearest": ",".join(genome_name(others[i]) for i in score["nearest"]),
                       "top_assigned": genome_name(others[score["top"]]),
                       "top_is_nearest": int(score["top_is_nearest"]),
                       "spearman": round(score["spearman"], 4),
                       "reads_with_nearest": round(score["reads_with_nearest"], 4),
                       "mean_set_size": round(score["mean_set_size"], 3),
                       "unassigned": score["unassigned"], "reads": num_reads}
                print(f"{label}  {method:8s} without {name}  errors {error_rate:.0%}  top {row['top_assigned']}  "
                      f"Spearman {row['spearman']}  reads with nearest {row['reads_with_nearest']}", flush=True)
                rows.append(row)
            del index  # free it before the next one is built
    return rows


def run(scale):
    rows = [row for row in saved_rows(TABLE) if row["scale"] != scale]  # keep the other scale
    warm_up()
    for label, directory in COLLECTIONS[scale].items():
        genomes = load_collection(directory, GENOMES)
        truth = true_distances(directory, GENOMES)
        for row in held_out_rows(genomes, truth, f"{scale}/{label}", ERROR_RATES, NUM_READS):
            rows.append({"scale": scale, "collection": label, **row})
        write_table(TABLE, rows)


# ============================================================ figures

def plot_groups(ax, table, column):
    """Draw one group per method and error rate, with a point for every genome
    left out and a bar at the mean. A method with no rows in the table is
    left out."""
    ticks = []
    for rate in sorted(table["error_rate"].unique()):
        for method in METHODS:
            points = table[(table["method"] == method) & (table["error_rate"] == rate)]
            if len(points) == 0:
                continue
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
