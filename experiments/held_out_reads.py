"""Reads from a genome that is not in the index: do they point to its nearest relatives?

    python -m experiments.held_out_reads run          # 100 kb collections, about a minute
    python -m experiments.held_out_reads run --full   # also the 4.6 Mb collections, about 20 minutes
    python -m experiments.held_out_reads plot         # redraw from saved results

A new strain is never in the index. Its reads should then land on the indexed
genomes closest to it, which joins the project's two questions: assigning
reads, and knowing which genomes are similar.

Each of the 16 genomes of an ALF collection is left out in turn. The other 15
are indexed with their reverse complements, and reads drawn from the genome
left out are assigned by both methods:

bwt        backward search on the BWT (pangenome.bwt.index)
debruijn   the colored de Bruijn graph (pangenome.colored_debruijn, k = 31)

Reads. 2,000 reads of 150 bases per genome left out, from either strand,
without errors and with 1% substitution errors. Both methods get the same
reads.

Truth. The true distance from the genome left out to each indexed genome, on
ALF's true alignments (sequences.collection.load_truth). Its nearest relatives
are the indexed genomes at the smallest distance.

Scores, per genome left out. A read counts 1 for the genome it is assigned to,
split evenly when it is assigned to several; that gives every indexed genome
a share of the reads.
    top_is_nearest       the genome with the largest share is a nearest relative
    spearman             rank correlation between the shares and the true
                         distances, sign flipped so 1 means reads go to
                         genomes in order of closeness
    reads_with_nearest   share of reads whose assigned set includes a nearest
                         relative
    mean_set_size        genomes per assigned read
    unassigned           reads assigned to no genome

Collections: data/alf_small/d0.001 and d0.01 (python -m alfsim suite --small),
and with --full data/alf/d0.001 and d0.01. Points already saved are kept.

Outputs in results/held_out_reads/: held_out.tsv, held_out_<scale>.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pangenome.bwt.index import LATEST, index_class
from pangenome.colored_debruijn import DEFAULT_K
from pangenome.colored_debruijn.assign_reads import assign as assign_by_kmers
from pangenome.colored_debruijn.packed import PackedColorTable
from pangenome.scoring import spearman
from sequences.collection import genome_name, load_truth, read_genomes
from sequences.sampling import substitute
from sequences.seq import revcomp, rng_for

from .common import log, read_records, read_table, write_table
from .figures import AQUA, BLUE, INK, INK2, MUTED, SURFACE, plain, percent, pyplot, save, style_axes

OUT = Path("results/held_out_reads")
SEED = 447
NUM_READS = 2000
READ_LENGTH = 150
MIN_LENGTH = 20
GENOMES = 16
ERROR_RATES = [0.0, 0.01]
COLLECTIONS = {  # scale -> [(label, directory)]
    "small": [("0.1% divergence", "data/alf_small/d0.001"), ("1% divergence", "data/alf_small/d0.01")],
    "full": [("0.1% divergence", "data/alf/d0.001"), ("1% divergence", "data/alf/d0.01")],
}
COLUMNS = ["scale", "collection", "method", "error_rate", "held_out", "nearest", "top_assigned", "top_is_nearest",
           "spearman", "reads_with_nearest", "mean_set_size", "unassigned", "reads"]


def build_bwt(genomes: list[str]):
    return index_class(LATEST).build(genomes)


def assign_bwt(index, reads: list[str]) -> list[list[int]]:
    return index.assign(reads, MIN_LENGTH)


def build_debruijn(genomes: list[str]) -> PackedColorTable:
    return PackedColorTable.build(genomes, DEFAULT_K)


def assign_debruijn(table: PackedColorTable, reads: list[str]) -> list[list[int]]:
    return assign_by_kmers(table, reads)[0]


# method -> (colour, name, build, assign)
METHODS = {"bwt": (BLUE, "BWT backward search", build_bwt, assign_bwt),
           "debruijn": (AQUA, f"de Bruijn graph, k = {DEFAULT_K}", build_debruijn, assign_debruijn)}


def sample(genome: str, error_rate: float, label: str) -> list[str]:
    """Reads from either strand of one genome, with substitution errors."""
    rng = rng_for(SEED, "held_out_reads", label, error_rate)
    reads = []
    for _ in range(NUM_READS):
        offset = rng.randrange(len(genome) - READ_LENGTH + 1)
        window = genome[offset:offset + READ_LENGTH]
        reads.append(substitute(revcomp(window) if rng.random() < 0.5 else window, rng, error_rate)[0])
    return reads


def score(assigned: list[list[int]], distance: np.ndarray) -> dict:
    """Scores of one genome left out; see the module docstring. assigned holds
    positions in the index, distance[i] the true distance to indexed genome i."""
    nearest = set(np.nonzero(distance <= distance.min() * (1 + 1e-9))[0].tolist())
    share = np.zeros(len(distance))
    with_nearest = sizes = with_assignment = 0
    for genomes in assigned:
        if not genomes:
            continue
        with_assignment += 1
        sizes += len(genomes)
        with_nearest += bool(nearest & set(genomes))
        share[genomes] += 1 / len(genomes)
    top = int(share.argmax())
    return {"nearest": sorted(nearest), "top": top, "top_is_nearest": bool(share[top] > 0 and top in nearest),
            "spearman": 0.0 if np.ptp(share) == 0 else -spearman(share, distance),
            "reads_with_nearest": with_nearest / len(assigned),
            "mean_set_size": sizes / max(with_assignment, 1), "unassigned": len(assigned) - with_assignment}


def read_rows() -> list[dict]:
    return read_records(OUT / "held_out.tsv")


def run(scales: list[str]) -> None:
    rows = read_rows()
    done = {(r["scale"], r["collection"], r["method"], r["error_rate"], r["held_out"]) for r in rows}
    tiny = ["ACGTACGTTGCA" * 4, "ACGTTCGTTGCA" * 4]
    for _color, _name, build, assign in METHODS.values():  # compile before the first real index
        assign(build(tiny), tiny)
    for scale in scales:
        for label, directory in COLLECTIONS[scale]:
            if not Path(directory).exists():
                raise SystemExit(f"{directory} not found; run: python -m alfsim suite" + (" --small" * (scale == "small")))
            genomes = read_genomes(directory, GENOMES)
            truth = load_truth(directory, GENOMES)[0]
            for held_out in range(GENOMES):
                others = [g for g in range(GENOMES) if g != held_out]
                name = genome_name(held_out)
                samples = {}  # error rate -> reads: the same reads for every method
                for method, (_color, _name, build, assign) in METHODS.items():
                    missing = [e for e in ERROR_RATES if (scale, label, method, f"{e:g}", name) not in done]
                    if not missing:
                        continue
                    index = build([genomes[g] for g in others])
                    for error_rate in missing:
                        if error_rate not in samples:
                            samples[error_rate] = sample(genomes[held_out], error_rate, f"{scale}/{label}/{name}")
                        result = score(assign(index, samples[error_rate]), truth[held_out, others])
                        rows.append({
                            "scale": scale, "collection": label, "method": method, "error_rate": f"{error_rate:g}",
                            "held_out": name,
                            "nearest": ",".join(genome_name(others[i]) for i in result["nearest"]),
                            "top_assigned": genome_name(others[result["top"]]),
                            "top_is_nearest": int(result["top_is_nearest"]), "spearman": f"{result['spearman']:.4f}",
                            "reads_with_nearest": f"{result['reads_with_nearest']:.4f}",
                            "mean_set_size": f"{result['mean_set_size']:.3f}", "unassigned": result["unassigned"],
                            "reads": NUM_READS,
                        })
                        log(f"{scale:5s} {label:16s} {method:8s} without {name}  errors {error_rate:3.0%}  top "
                            f"{rows[-1]['top_assigned']} ({'nearest' if result['top_is_nearest'] else 'not nearest'})  "
                            f"Spearman {rows[-1]['spearman']}  reads with nearest {rows[-1]['reads_with_nearest']}")
                    del index
                    write_table(OUT / "held_out.tsv", COLUMNS, rows)


def plot_scale(plt, FuncFormatter, table, scale: str) -> None:
    mine = table[table["scale"] == scale]
    if mine.empty:
        return
    labels = [label for label, _ in COLLECTIONS[scale] if (mine["collection"] == label).any()]
    fig = plt.figure(figsize=(13, 8.6), facecolor=SURFACE)
    fig.text(0.06, 0.955, "Reads from a genome that is not in the index", fontsize=14, color=INK, fontweight="bold")
    fig.text(0.06, 0.925, f"Each of {GENOMES} ALF genomes left out in turn and its reads assigned to the other "
             f"{GENOMES - 1}. One point per genome left out; the bar is the mean.", fontsize=10, color=INK2)
    fig.text(0.06, 0.018, f"{NUM_READS:,} reads of {READ_LENGTH} bases per genome left out, from either strand; "
             "both methods index the other genomes with their reverse complements and get the same reads.\n"
             "A read counts 1 for its assigned genome, split evenly over several. Nearest relatives: the indexed "
             "genomes at the smallest true distance on ALF's alignments.\nBWT: genomes sharing the most bases with "
             f"the read in exactly matching pieces of at least {MIN_LENGTH} bases. de Bruijn graph: genomes "
             f"containing the most of the read's k-mers (k = {DEFAULT_K}).", fontsize=8.5, color=MUTED)
    groups = [(method, rate) for rate in ERROR_RATES for method in METHODS]
    panels = [("spearman", "Reads go to genomes in order of closeness", plain,
               "Rank correlation of read share with true distance, 1 = perfect order"),
              ("reads_with_nearest", "Reads whose assigned set includes a nearest relative", percent,
               "Share of the reads of the genome left out")]
    spread = np.linspace(-0.22, 0.22, GENOMES)
    for row, (field, title, formatter, subtitle) in enumerate(panels):
        floor = min(0.0, float(mine[field].min())) if field == "spearman" else 0.0
        for col, label in enumerate(labels):
            ax = fig.add_axes([0.08 + col * 0.46, 0.56 - row * 0.4, 0.36, 0.26])
            style_axes(ax)
            for x, (method, rate) in enumerate(groups):
                points = mine[(mine["collection"] == label) & (mine["method"] == method)
                              & (mine["error_rate"] == rate)].sort_values("held_out")
                if points.empty:
                    continue
                color = METHODS[method][0]
                values = points[field].to_numpy(dtype=float)
                ax.scatter(x + spread[:len(values)], values, s=22, color=color, alpha=0.55, linewidths=0, zorder=3)
                ax.plot([x - 0.3, x + 0.3], [values.mean(), values.mean()], color=color, linewidth=2.5, zorder=4,
                        solid_capstyle="round")
                if row == 0:
                    right = int(points["top_is_nearest"].sum())
                    ax.text(x, 1.09, f"{right}/{len(points)}", ha="center", fontsize=9.5, color=INK2)
            if row == 0:
                ax.text(-0.5, 1.2, "Genomes left out whose largest share of reads goes to a nearest relative:",
                        fontsize=9, color=INK2)
            ticks = [f"{'BWT' if method == 'bwt' else 'de Bruijn'}\n{'no errors' if rate == 0 else f'{rate:.0%} errors'}"
                     for method, rate in groups]
            ax.set_xticks(range(len(groups)), ticks)
            ax.set_xlim(-0.6, len(groups) - 0.4)
            ax.set_ylim(floor - 0.03, 1.3 if row == 0 else 1.05)
            ax.set_yticks([t for t in ax.get_yticks() if floor - 0.03 <= t <= 1 + 1e-9])
            ax.yaxis.set_major_formatter(FuncFormatter(formatter))
            ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=22, fontweight="bold")
            ax.text(0, 1.04, f"{subtitle}. Collection at {label}.", transform=ax.transAxes, fontsize=9, color=INK2)
    save(fig, OUT / f"held_out_{scale}.png")
    plt.close(fig)


def plot() -> None:
    from matplotlib.ticker import FuncFormatter

    plt = pyplot()
    table = read_table(OUT / "held_out.tsv")
    if table.empty:
        return
    for scale in COLLECTIONS:
        plot_scale(plt, FuncFormatter, table, scale)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.held_out_reads", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "plot"])
    parser.add_argument("--full", action="store_true", help="also run the full-size collections")
    args = parser.parse_args(argv)
    if args.command == "run":
        run(["small", "full"] if args.full else ["small"])
    plot()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
