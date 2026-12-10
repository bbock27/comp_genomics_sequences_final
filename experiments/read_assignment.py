"""Read assignment, BWT against de Bruijn graph: how often does a read get the right set of genomes?

    python -m experiments.read_assignment run          # 100 kb collections, about a minute
    python -m experiments.read_assignment run --full   # also the 4.6 Mb collections, needs ~8 GB
    python -m experiments.read_assignment plot         # redraw from saved results

For the first 2, 4, 8, and 16 genomes of an ALF collection, both methods index
those genomes with their reverse complements and assign the same reads:

bwt        backward search on the BWT (pangenome.bwt.index): a read goes to
           the genomes that share the most bases with it in exactly matching
           pieces of 20 bases or more
debruijn   the colored de Bruijn graph (pangenome.colored_debruijn, k = 31,
           step packed): a read goes to the genomes that contain the most of
           its k-mers

Reads. 5,000 reads of 150 bases per point, drawn uniformly from the indexed
genomes, each from either strand, with substitution errors at 0%, 1%, 2%, and
5% per base.

Truth. The genomes that contain the read's error-free original on either
strand, by exact string search. Every one of them is an equally correct
source, so the target is that whole set.

Scores, per point
    exact set      share of reads whose assigned set equals the true set
    source found   share of reads whose assigned set includes the genome the
                   read was drawn from
    precision      assigned genomes that are true, averaged over assigned reads
    recall         true genomes that were assigned, averaged over reads
    unassigned     reads with no matching piece (bwt) or no k-mer in the graph (debruijn)

Collections: data/alf_small/d0.001 and d0.01 (python -m alfsim suite --small),
and with --full data/alf/d0.001 and d0.01 (python -m alfsim suite). Points
already saved are kept: run only measures what is missing.

Outputs in results/read_assignment/: assignment.tsv, and for each scale
read_assignment_<scale>.png (bwt), read_assignment_<scale>_debruijn.png, and
methods_<scale>.png (the two side by side at 16 genomes).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pangenome.bwt.index import FMIndex
from pangenome.colored_debruijn import DEFAULT_K
from pangenome.colored_debruijn.assign_reads import assign as assign_by_kmers
from pangenome.colored_debruijn.packed import PackedColorTable
from pangenome.scoring import score_reads as score
from sequences.collection import read_genomes
from sequences.sampling import pick_window, substitute
from sequences.seq import revcomp, rng_for
from sequences.truth import exact_presence

from .common import log, read_records, read_table, write_table
from .figures import AQUA, BLUE, INK, INK2, MUTED, SURFACE, draw_line, legend, percent, pyplot, save, style_axes

OUT = Path("results/read_assignment")
SEED = 447
NUM_READS = 5000
READ_LENGTH = 150
MIN_LENGTH = 20
SIZES = [2, 4, 8, 16]
ERROR_RATES = [0.0, 0.01, 0.02, 0.05]
COLLECTIONS = {  # scale -> [(label, directory)]
    "small": [("0.1% divergence", "data/alf_small/d0.001"), ("1% divergence", "data/alf_small/d0.01")],
    "full": [("0.1% divergence", "data/alf/d0.001"), ("1% divergence", "data/alf/d0.01")],
}
COLUMNS = ["scale", "collection", "method", "genomes", "bases", "error_rate", "reads", "mean_true_set", "exact_set",
           "source_found", "precision", "recall", "unassigned", "build_seconds", "assign_seconds"]



def build_bwt(genomes: list[str]) -> FMIndex:
    return FMIndex.build(genomes)


def assign_bwt(index: FMIndex, reads: list[str]) -> list[list[int]]:
    return index.assign(reads, MIN_LENGTH)


def build_debruijn(genomes: list[str]) -> PackedColorTable:
    return PackedColorTable.build(genomes, DEFAULT_K)


def assign_debruijn(table: PackedColorTable, reads: list[str]) -> list[list[int]]:
    return assign_by_kmers(table, reads)[0]


# method -> (colour, title of its figure, what it indexes and how it assigns, build, assign)
METHODS = {
    "bwt": (BLUE, "Assigning reads to genomes by backward search on the BWT",
            "Index: the genomes and their reverse "
            f"complements.\nA read is assigned to the genomes sharing the most bases with it in exactly matching "
            f"pieces of at least {MIN_LENGTH} bases.", build_bwt, assign_bwt),
    "debruijn": (AQUA, "Assigning reads to genomes with the colored de Bruijn graph",
                 f"Graph: the k-mers (k = {DEFAULT_K}) of the genomes and their reverse "
                 "complements.\nA read is assigned to the genomes that contain the most of its k-mers.",
                 build_debruijn, assign_debruijn),
}
NAMES = {"bwt": "BWT backward search", "debruijn": f"de Bruijn graph, k = {DEFAULT_K}"}

ERROR_COLORS = {0.0: "#0d366b", 0.01: "#256abf", 0.02: "#3987e5", 0.05: "#9ec5f4"}  # dark = no errors


def read_rows() -> list[dict]:
    return read_records(OUT / "assignment.tsv")


def write_rows(rows: list[dict]) -> None:
    write_table(OUT / "assignment.tsv", COLUMNS, rows)


def sample(genomes: list[str], error_rate: float, label: str) -> tuple[list[str], dict[str, tuple[int, list[int]]]]:
    """Reads from either strand with substitution errors, and their truth:
    {read id: (source genome, genomes holding the error-free read on either strand)}."""
    rng = rng_for(SEED, "read_assignment", label, len(genomes), error_rate)
    reads, sources, windows = [], [], []
    for _ in range(NUM_READS):
        g, offset = pick_window(genomes, rng, READ_LENGTH)
        window = genomes[g][offset:offset + READ_LENGTH]
        seq = revcomp(window) if rng.random() < 0.5 else window
        reads.append(substitute(seq, rng, error_rate)[0])
        sources.append(g)
        windows.append(window)
    forward = exact_presence(windows, genomes)
    reverse = exact_presence([revcomp(w) for w in windows], genomes)
    truth = {}
    for i, source in enumerate(sources):
        truth[f"r{i}"] = (source, sorted(set(forward[i]) | set(reverse[i])))
    return reads, truth


def run(scales: list[str]) -> None:
    rows = read_rows()
    done = {(r["scale"], r["collection"], r["method"], r["genomes"], r["error_rate"]) for r in rows}
    tiny = ["ACGTACGTTGCA" * 4, "ACGTTCGTTGCA" * 4]
    for _color, _title, _note, build, assign in METHODS.values():  # compile before timing
        assign(build(tiny), tiny)
    for scale in scales:
        for label, directory in COLLECTIONS[scale]:
            if not Path(directory).exists():
                raise SystemExit(f"{directory} not found; run: python -m alfsim suite" + (" --small" * (scale == "small")))
            for n in SIZES:
                genomes = None
                samples = {}  # error rate -> (reads, truth): the same reads for every method
                for method, (_color, _title, _note, build, assign) in METHODS.items():
                    missing = [e for e in ERROR_RATES if (scale, label, method, str(n), f"{e:g}") not in done]
                    if not missing:
                        continue
                    if genomes is None:
                        genomes = read_genomes(directory, n)
                    start = time.perf_counter()
                    index = build(genomes)
                    build_seconds = time.perf_counter() - start
                    for error_rate in missing:
                        if error_rate not in samples:
                            samples[error_rate] = sample(genomes, error_rate, f"{scale}/{label}")
                        reads, truth = samples[error_rate]
                        start = time.perf_counter()
                        assigned = assign(index, reads)
                        seconds = time.perf_counter() - start
                        result = score(list(truth), assigned, truth)
                        rows.append({
                            "scale": scale, "collection": label, "method": method, "genomes": n,
                            "bases": sum(len(g) for g in genomes),
                            "error_rate": f"{error_rate:g}", "reads": NUM_READS,
                            "mean_true_set": f"{np.mean([len(t[1]) for t in truth.values()]):.3f}",
                            "exact_set": f"{result['exact_set'] / NUM_READS:.4f}",
                            "source_found": f"{result['source_found'] / NUM_READS:.4f}",
                            "precision": f"{result['precision']:.4f}", "recall": f"{result['recall']:.4f}",
                            "unassigned": NUM_READS - result["assigned"], "build_seconds": f"{build_seconds:.2f}",
                            "assign_seconds": f"{seconds:.3f}",
                        })
                        log(f"{scale:5s} {label:16s} {method:8s} {n:2d} genomes  errors {error_rate:4.0%}  exact set "
                            f"{rows[-1]['exact_set']}  source found {rows[-1]['source_found']}  unassigned "
                            f"{rows[-1]['unassigned']}  (build {build_seconds:.1f} s, assign {seconds:.2f} s)")
                        write_rows(rows)
                    del index


def plot_scale(plt, FuncFormatter, table: pd.DataFrame, scale: str, method: str) -> None:
    mine = table[(table["scale"] == scale) & (table["method"] == method)]
    if mine.empty:
        return
    _color, title, note, _build, _assign = METHODS[method]
    labels = [label for label, _ in COLLECTIONS[scale] if (mine["collection"] == label).any()]
    size = int((mine["bases"] / mine["genomes"]).max())
    length = f"{size / 1e6:.1f} Mb" if size >= 1e6 else f"{size / 1e3:.0f} kb"
    fig = plt.figure(figsize=(13, 8.6), facecolor=SURFACE)
    fig.text(0.06, 0.955, title, fontsize=14, color=INK, fontweight="bold")
    fig.text(0.06, 0.925, f"Substitution errors per base in the reads: darker = fewer. ALF genomes of {length}.",
             fontsize=10, color=INK2)
    fig.text(0.06, 0.025, f"{NUM_READS:,} reads of {READ_LENGTH} bases per point, from either strand of the first "
             f"2, 4, 8, 16 genomes of an ALF collection (E. coli K-12 root). {note} True set: genomes "
             "containing the error-free read on either strand.", fontsize=8.5, color=MUTED)
    panels = [("exact_set", "Assigned set equals the true set"),
              ("source_found", "Assigned set includes the genome the read came from")]
    for row, (field, title) in enumerate(panels):
        # one y range per row of panels, so the two collections compare directly
        lowest = mine[field].min()
        floor = max(0.0, np.floor(lowest * 20 - 0.5) / 20)
        gap = (1 - floor) * 0.068  # least distance between two line labels
        for col, label in enumerate(labels):
            ax = fig.add_axes([0.08 + col * 0.46, 0.55 - row * 0.4, 0.36, 0.28])
            style_axes(ax)
            ends = []
            for rate, color in ERROR_COLORS.items():
                points = mine[(mine["collection"] == label) & (mine["error_rate"] == rate)].sort_values("genomes")
                if points.empty:
                    continue
                xs = np.log2(points["genomes"]).tolist()
                ys = points[field].tolist()
                draw_line(ax, xs, ys, color, None)
                ends.append((ys[-1], xs[-1], f"{rate:.0%} errors" if rate else "no errors"))
            # label each line at its end, top down, pushing labels apart where lines end close together
            at = 2.0
            for y, x, text in sorted(ends, reverse=True):
                at = min(y, at - gap)
                ax.annotate(text, xy=(x, at), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9,
                            color=INK2, annotation_clip=False)
            ax.set_xticks([np.log2(n) for n in SIZES], [str(n) for n in SIZES])
            ax.set_xlim(np.log2(SIZES[0]) - 0.2, np.log2(SIZES[-1]) + 0.2)
            ax.set_ylim(floor, 1 + (1 - floor) * 0.04)
            ax.set_yticks([t for t in ax.get_yticks() if floor - 1e-9 <= t <= 1 + 1e-9])
            ax.yaxis.set_major_formatter(FuncFormatter(percent))
            if row == len(panels) - 1:
                ax.set_xlabel("Genomes in the index", labelpad=8, color=INK2)
            if col == 0:
                ax.set_ylabel("Share of reads", labelpad=8, color=INK2)
            ax.set_title(f"{title}", loc="left", fontsize=11.5, color=INK, pad=22, fontweight="bold")
            ax.text(0, 1.04, f"Collection at {label}, root to deepest leaf", transform=ax.transAxes, fontsize=9.5,
                    color=INK2)
    save(fig, OUT / (f"read_assignment_{scale}.png" if method == "bwt" else f"read_assignment_{scale}_{method}.png"))
    plt.close(fig)


def plot_methods(plt, FuncFormatter, table: pd.DataFrame, scale: str) -> None:
    """The two methods on the same reads, at the largest collection size."""
    mine = table[(table["scale"] == scale) & (table["genomes"] == SIZES[-1])]
    if mine["method"].nunique() < 2:
        return
    labels = [label for label, _ in COLLECTIONS[scale] if (mine["collection"] == label).any()]
    size = int((mine["bases"] / mine["genomes"]).max())
    length = f"{size / 1e6:.1f} Mb" if size >= 1e6 else f"{size / 1e3:.0f} kb"
    fig = plt.figure(figsize=(13, 8.6), facecolor=SURFACE)
    fig.text(0.06, 0.955, "Read assignment: BWT backward search against the colored de Bruijn graph", fontsize=14,
             color=INK, fontweight="bold")
    fig.text(0.06, 0.925, f"The same reads given to both methods. {SIZES[-1]} ALF genomes of {length} in the index.",
             fontsize=10, color=INK2)
    fig.text(0.06, 0.018, f"{NUM_READS:,} reads of {READ_LENGTH} bases per point, from either strand of the "
             f"{SIZES[-1]} genomes of an ALF collection (E. coli K-12 root); both methods index the genomes and "
             "their reverse complements.\n"
             f"BWT: genomes sharing the most bases with the read in exactly matching pieces of at least {MIN_LENGTH} "
             f"bases. de Bruijn graph: genomes containing the most of the read's k-mers (k = {DEFAULT_K}).\nTrue set: "
             "genomes containing the error-free read on either strand.", fontsize=8.5, color=MUTED)
    panels = [("exact_set", "Assigned set equals the true set"),
              ("source_found", "Assigned set includes the genome the read came from")]
    for row, (field, title) in enumerate(panels):
        floor = max(0.0, np.floor(mine[field].min() * 20 - 0.5) / 20)
        for col, label in enumerate(labels):
            ax = fig.add_axes([0.08 + col * 0.46, 0.55 - row * 0.4, 0.36, 0.28])
            style_axes(ax)
            for method, name in NAMES.items():
                points = mine[(mine["collection"] == label) & (mine["method"] == method)].sort_values("error_rate")
                xs = [ERROR_RATES.index(rate) for rate in points["error_rate"]]
                draw_line(ax, xs, points[field].tolist(), METHODS[method][0], name)
            ax.set_xticks(range(len(ERROR_RATES)), [f"{rate:.0%}" for rate in ERROR_RATES])
            ax.set_xlim(-0.3, len(ERROR_RATES) - 0.7)
            ax.set_ylim(floor, 1 + (1 - floor) * 0.04)
            ax.set_yticks([t for t in ax.get_yticks() if floor - 1e-9 <= t <= 1 + 1e-9])
            ax.yaxis.set_major_formatter(FuncFormatter(percent))
            if row == len(panels) - 1:
                ax.set_xlabel("Substitution errors per base in the reads", labelpad=8, color=INK2)
            if col == 0:
                ax.set_ylabel("Share of reads", labelpad=8, color=INK2)
            if row == 0 and col == 0:
                legend(ax, "lower left")
            ax.set_title(f"{title}", loc="left", fontsize=11.5, color=INK, pad=22, fontweight="bold")
            ax.text(0, 1.04, f"Collection at {label}, root to deepest leaf", transform=ax.transAxes, fontsize=9.5,
                    color=INK2)
    save(fig, OUT / f"methods_{scale}.png")
    plt.close(fig)


def plot() -> None:
    from matplotlib.ticker import FuncFormatter

    plt = pyplot()
    table = read_table(OUT / "assignment.tsv")
    for scale in COLLECTIONS:
        for method in METHODS:
            plot_scale(plt, FuncFormatter, table, scale, method)
        plot_methods(plt, FuncFormatter, table, scale)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.read_assignment", description=__doc__,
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
