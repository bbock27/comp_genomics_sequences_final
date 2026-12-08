"""Serial against parallel: the four BWT run-count similarity versions.

    python -m experiments.bwt_similarity_parallel run     # measure, then plot
    python -m experiments.bwt_similarity_parallel plot    # redraw from saved measurements

On one collection, measures wall-clock time for

single             one BWT, serial sweep            (pangenome.bwt.similarity)
single_parallel    one BWT, sweep on several cores  (--method parallel)
naive              one BWT per pair, one at a time  (--method naive)
naive_parallel     one BWT per pair, several at once (--method naive_parallel)

Every genome is indexed with its reverse complement, as in the tools
themselves, with the parallel versions repeated at 2, 4, 8, ... workers up to the number
of cores. The single BWT is built once and reused for every sweep
measurement, since the build is the same serial code in both single versions;
their totals are that one build time plus each sweep time.

Results go to results/bwt_similarity_parallel_comparison/<collection>_nNNN/.
"""

from __future__ import annotations

import argparse
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sequences.collection import read_genomes
from pangenome.bwt.construction import build_bwt
from pangenome.bwt.similarity import (pairwise_runs, pairwise_runs_parallel, similarity_naive,
                                      similarity_naive_parallel)
from .common import log, read_table, write_table
from .figures import BLUE, GRID, INK, INK2, MUTED, ORANGE, SURFACE, format_seconds, plain, pyplot, save

RESULTS = Path("results/bwt_similarity_parallel_comparison")
COLUMNS = ["method", "workers", "seconds", "build_seconds", "sweep_seconds"]


def worker_counts(limit: int) -> list[int]:
    counts, w = [], 2
    while w < limit:
        counts.append(w)
        w *= 2
    return counts + [limit]


def run(collection: str, num_genomes: int | None, max_workers: int, out: Path) -> None:
    genomes = read_genomes(collection, num_genomes)
    d = len(genomes)
    counts = worker_counts(max_workers)
    out.mkdir(parents=True, exist_ok=True)
    total = 2 * sum(len(g) + 1 for g in genomes)  # both strands, with terminators
    (out / "machine.txt").write_text(
        f"host\t{platform.node()}\nprocessor\t{platform.processor() or platform.machine()}\n"
        f"cores\t{os.cpu_count()}\ncollection\t{collection}\ngenomes\t{d}\ncharacters\t{total}\n")
    log(f"{d} genomes, {total} characters, up to {max_workers} workers")

    # compile both numba loops on a tiny input so compilation is not timed
    warm_bwt, warm_doc = build_bwt(["ACGTACGT", "ACGTTCGT", "TTGACA"], both_strands=True)
    pairwise_runs(warm_bwt, warm_doc, 3)
    pairwise_runs_parallel(warm_bwt, warm_doc, 3, 2)

    rows = []

    def record(method: str, workers: int, seconds: float, build: float | None, sweep: float | None) -> None:
        rows.append([method, workers, f"{seconds:.3f}", "-" if build is None else f"{build:.3f}",
                     "-" if sweep is None else f"{sweep:.3f}"])
        write_table(out / "measurements.tsv", COLUMNS, rows)  # after every measurement
        log(f"  {method:16s} workers {workers:3d}  {seconds:9.2f} s"
            + ("" if sweep is None else f"   (build {build:.2f} s, sweep {sweep:.3f} s)"))

    start = time.perf_counter()
    bwt, doc = build_bwt(genomes, both_strands=True)
    build = time.perf_counter() - start

    start = time.perf_counter()
    reference = pairwise_runs(bwt, doc, d)
    sweep = time.perf_counter() - start
    record("single", 1, build + sweep, build, sweep)

    for workers in [1] + counts:
        start = time.perf_counter()
        got = pairwise_runs_parallel(bwt, doc, d, workers)
        sweep = time.perf_counter() - start
        if not np.array_equal(got, reference):
            raise SystemExit(f"parallel sweep with {workers} workers disagrees with the serial sweep")
        record("single_parallel", workers, build + sweep, build, sweep)
    del bwt, doc

    for workers in reversed(counts):  # fastest first, so partial results are useful
        start = time.perf_counter()
        got = similarity_naive_parallel(genomes, workers)
        seconds = time.perf_counter() - start
        if not np.array_equal(got["runs"], reference):
            raise SystemExit(f"parallel naive with {workers} workers disagrees with the single-BWT sweep")
        record("naive_parallel", workers, seconds, None, None)

    start = time.perf_counter()
    got = similarity_naive(genomes)
    seconds = time.perf_counter() - start
    if not np.array_equal(got["runs"], reference):
        raise SystemExit("serial naive disagrees with the single-BWT sweep")
    record("naive", 1, seconds, None, None)


# --------------------------------------------------------------------------
# plotting
# --------------------------------------------------------------------------



def load(out: Path) -> tuple[pd.DataFrame, dict]:
    rows = read_table(out / "measurements.tsv", missing=("-",))
    machine = dict(line.split("\t") for line in (out / "machine.txt").read_text().splitlines())
    return rows, machine


def series(rows: pd.DataFrame, method: str, field: str) -> tuple[list[int], list[float]]:
    points = rows[(rows["method"] == method) & rows[field].notna()].sort_values(["workers", field])
    return points["workers"].tolist(), points[field].astype(float).tolist()


def duration(value: float) -> str:
    """A measured time for a label, to three significant digits."""
    if value >= 600:
        return f"{round(value / 60, 1):g} min"
    return f"{float(f'{value:.3g}'):g} s"


def plot(out: Path) -> None:
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    plt = pyplot()
    rows, machine = load(out)
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.6), facecolor=SURFACE)

    single_serial = series(rows, "single", "seconds")[1][0]
    naive_serial = series(rows, "naive", "seconds")
    sx, sy = series(rows, "single_parallel", "seconds")
    nx, ny = series(rows, "naive_parallel", "seconds")
    if naive_serial[1]:
        nx, ny = [1] + nx, [naive_serial[1][0]] + ny
    sweep_x, sweep_y = series(rows, "single_parallel", "sweep_seconds")
    ticks = sorted(set(sx) | set(nx))

    def style(ax, ylabel: str) -> None:
        ax.set_facecolor(SURFACE)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(plain))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(FuncFormatter(format_seconds))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.minorticks_off()
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.grid(axis="y", which="major", color=GRID, linewidth=1, zorder=0)
        ax.tick_params(length=0, which="both")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("Workers (cores used)", labelpad=8)
        ax.set_ylabel(ylabel, labelpad=8)
        ax.margins(x=0.06, y=0.16)

    def line(ax, xs, ys, color, label) -> None:
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE,
                markeredgewidth=1.5, solid_capstyle="round", solid_joinstyle="round", zorder=3, label=label)

    # left: total time of both methods
    line(left, sx, sy, BLUE, "Single BWT, parallel sweep")
    line(left, nx, ny, ORANGE, "Naive pairwise BWTs, parallel")
    style(left, "Total time")
    left.annotate(f"{duration(sy[-1])}", xy=(sx[-1], sy[-1]), xytext=(0, 9), textcoords="offset points",
                  ha="center", fontsize=9.5, color=INK2)
    left.annotate(f"{duration(ny[-1])}", xy=(nx[-1], ny[-1]), xytext=(0, 9),
                  textcoords="offset points", ha="center", fontsize=9.5, color=INK2)
    left.annotate(f"{duration(ny[0])}", xy=(nx[0], ny[0]), xytext=(0, 9), textcoords="offset points",
                  ha="center", fontsize=9.5, color=INK2)
    faster = "naive" if ny[-1] < sy[-1] else "single BWT"
    ratio = max(ny[-1], sy[-1]) / min(ny[-1], sy[-1])
    left.set_title("Whole computation", loc="left", fontsize=11.5, color=INK, pad=24, fontweight="bold")
    left.text(0, 1.03, f"naive is {ny[0] / ny[-1]:.0f}× faster at {nx[-1]} workers than at 1; "
              f"{faster} is then {ratio:.1f}× faster", transform=left.transAxes, fontsize=9.5, color=INK2)
    left.legend(loc="upper right", frameon=False, fontsize=9.5, labelcolor=INK2, handlelength=2.2)

    # right: the sweep alone
    line(right, sweep_x, sweep_y, BLUE, "Sweep only")
    style(right, "Sweep time")
    right.set_title("The sweep alone (single-BWT method)", loc="left", fontsize=11.5, color=INK, pad=24,
                    fontweight="bold")
    build = float(rows.loc[rows["method"] == "single", "build_seconds"].iloc[0])
    right.text(0, 1.03, f"{sweep_y[0] / sweep_y[-1]:.0f}× faster at {sweep_x[-1]} workers, but building the BWT "
               f"takes {duration(round(build, 1))} on one core", transform=right.transAxes, fontsize=9.5,
               color=INK2)
    right.annotate(f"{sweep_y[0]:.2f} s", xy=(sweep_x[0], sweep_y[0]), xytext=(0, 9), textcoords="offset points",
                   ha="center", fontsize=9.5, color=INK2)
    right.annotate(f"{sweep_y[-1]:.2f} s", xy=(sweep_x[-1], sweep_y[-1]), xytext=(0, 9), textcoords="offset points",
                   ha="center", fontsize=9.5, color=INK2)

    fig.suptitle("BWT run-count similarity: what extra cores buy", x=0.1, y=0.98, ha="left", fontsize=14,
                 color=INK, fontweight="bold")
    fig.text(0.1, 0.015, f"{machine['genomes']} genomes, {int(machine['characters']) / 1e6:.0f} million characters "
             f"on both strands ({machine['collection']}). {machine['cores']} cores, host {machine['host']}. Both axes logarithmic. "
             f"One run per point. Serial single-BWT total: {duration(round(single_serial, 1))}.",
             fontsize=8.5, color=MUTED)
    fig.subplots_adjust(left=0.1, right=0.975, top=0.8, bottom=0.17, wspace=0.22)
    save(fig, out / "parallel.png", dpi=170)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.bwt_similarity_parallel", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "plot"])
    parser.add_argument("--collection", default="data/alf/d0.01",
                        help="collection directory: an ALF run or one with genomes.fasta (default data/alf/d0.01)")
    parser.add_argument("--num-genomes", type=int)
    parser.add_argument("--max-workers", type=int, default=os.cpu_count())
    args = parser.parse_args(argv)

    cdir = Path(args.collection)
    count = args.num_genomes or len(read_genomes(args.collection, None))
    out = RESULTS / f"{cdir.parent.name}_{cdir.name}_n{count:03d}"
    if args.command == "run":
        run(args.collection, args.num_genomes, args.max_workers, out)
    plot(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
