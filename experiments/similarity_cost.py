"""Time and memory of each way to compute genome similarity, and how much more cores help.

    python -m experiments.similarity_cost          # about an hour
    python -m experiments.similarity_cost --plot   # only redraw the figures

Four ways to get the similarity of every pair of a collection, on both strands:

    debruijn         the colored de Bruijn graph (dictionary table, k = 31)
    bwt_sweep_sais   one BWT of the whole collection built by SA-IS, then one
                     pass over its rows
    bwt_sweep        the same with the BWT built by prefix doubling
    bwt_pairwise     a separate BWT for every pair (prefix doubling)

The three BWT ways give the same run counts, so only their cost differs.

scaling   Two sweeps on ALF genomes at 1% divergence, all on one core. One
          varies the genome length (50 kb to 800 kb) with 8 genomes, the other
          the number of genomes (2 to 32) of 100 kb. Every point is run once
          for the time and once under tracemalloc for the peak memory
          allocated (peak_bytes).
cores     On the 16 genomes of data/alf_small/d0.01: the sweep on 1, 2, 4, ...
          numba threads and the pairwise method on as many processes, up to
          every core of the machine. Both use prefix doubling. The single BWT
          is built once (that part is serial) and reused for every sweep, so
          for the sweep rows seconds = build_seconds + sweep_seconds. Every
          result is checked against the run counts of the one-core sweep.

Writes results/similarity_cost/scaling.tsv, cores.tsv, scaling.png and cores.png.
"""

import argparse
import os
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pangenome.data.collection import read_genomes
from pangenome.data.alf_run import load_genomes
from pangenome.bwt.construction import bwt_prefix_doubling, bwt_sais, construct_from_genomes
from pangenome.bwt.fm_index import BwtIndex, pairwise_runs
from pangenome.debruijn.similarity import similarity_debruijn

from .helpers import K, alf_run, read_table, time_and_memory, write_table

OUT = "results/similarity_cost"
SIZE_SWEEP = [50_000, 100_000, 200_000, 400_000, 800_000]  # genome length, 8 genomes
COUNT_SWEEP = [2, 4, 8, 16, 32]  # genomes of 100 kb
CORES_COLLECTION = "data/alf_small/d0.01"


def debruijn(genomes):
    similarity_debruijn(genomes, K)


def bwt_sweep_sais(genomes):
    BwtIndex.similarity_sweep(genomes, builder=bwt_sais)


def bwt_sweep(genomes):
    BwtIndex.similarity_sweep(genomes, builder=bwt_prefix_doubling)


def bwt_pairwise(genomes):
    BwtIndex.similarity_naive(genomes, builder=bwt_prefix_doubling)


WAYS = {"debruijn": debruijn, "bwt_sweep_sais": bwt_sweep_sais, "bwt_sweep": bwt_sweep, "bwt_pairwise": bwt_pairwise}
LABELS = {"debruijn": "Colored de Bruijn graph", "bwt_sweep_sais": "Single BWT (SA-IS) + sweep",
          "bwt_sweep": "Single BWT (prefix doubling) + sweep", "bwt_pairwise": "One BWT per pair (prefix doubling)"}


def scaling():
    points = [("size", length, 8) for length in SIZE_SWEEP] + [("count", 100_000, count) for count in COUNT_SWEEP]
    tiny = load_genomes(alf_run(2000, 3, 0.01))
    for compute in WAYS.values():  # numba compiles here, so not inside a timed run
        compute(tiny)
    rows = []
    for sweep, length, count in points:
        genomes = load_genomes(alf_run(length, count, 0.01))
        for method, compute in WAYS.items():
            seconds, peak = time_and_memory(compute, genomes)
            rows.append({"sweep": sweep, "label": length if sweep == "size" else count, "genome_length": length,
                         "num_genomes": count, "divergence": 0.01, "method": method, "seconds": round(seconds, 3),
                         "peak_bytes": peak})
            print(f"scaling  {sweep}  {length} bases x {count}  {method:14s}  {seconds:8.2f} s  "
                  f"{peak / 1e6:8.1f} MB", flush=True)
        write_table(OUT + "/scaling.tsv", rows)


def cores():
    genomes = read_genomes(CORES_COLLECTION, None)
    d = len(genomes)
    workers = [w for w in [2, 4, 8, 16, 32, 64] if w < os.cpu_count()] + [os.cpu_count()]

    tiny = construct_from_genomes(["ACGTACGT", "ACGTTCGT", "TTGACA"], True, bwt_prefix_doubling)
    pairwise_runs(tiny.bwt, tiny.doc, 3)  # numba compiles here
    pairwise_runs(tiny.bwt, tiny.doc, 3, 2)

    rows = []
    start = time.perf_counter()
    built = construct_from_genomes(genomes, True, bwt_prefix_doubling)
    build = time.perf_counter() - start

    expected = pairwise_runs(built.bwt, built.doc, d)
    for w in [1] + workers:
        start = time.perf_counter()
        runs = pairwise_runs(built.bwt, built.doc, d, w)
        sweep = time.perf_counter() - start
        assert np.array_equal(runs, expected)
        rows.append({"method": "sweep", "workers": w, "seconds": round(build + sweep, 3),
                     "build_seconds": round(build, 3), "sweep_seconds": round(sweep, 3)})
        print(f"cores  sweep on {w} workers  {sweep:.3f} s (build {build:.2f} s)", flush=True)

    for w in [1] + workers:
        start = time.perf_counter()
        runs = BwtIndex.similarity_naive(genomes, workers=w)["runs"]
        seconds = time.perf_counter() - start
        assert np.array_equal(runs, expected)
        rows.append({"method": "naive", "workers": w, "seconds": round(seconds, 3)})
        print(f"cores  one BWT per pair on {w} workers  {seconds:.2f} s", flush=True)
        write_table(OUT + "/cores.tsv", rows)


def plot_scaling():
    table = read_table(OUT + "/scaling.tsv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey="row")
    sweeps = [("size", "genome_length", "Genome length (bases), 8 genomes"),
              ("count", "num_genomes", "Number of genomes, 100 kb each")]
    for row, (column, ylabel) in enumerate([("seconds", "Seconds"), ("peak_bytes", "Peak working memory (MB)")]):
        for col, (sweep, x, xlabel) in enumerate(sweeps):
            ax = axes[row][col]
            for method in WAYS:
                mine = table[(table["sweep"] == sweep) & (table["method"] == method)]
                y = mine[column] / 1e6 if column == "peak_bytes" else mine[column]
                ax.plot(mine[x], y, marker="o", label=LABELS[method])
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.grid(alpha=0.3)
            if row == 1:
                ax.set_xlabel(xlabel)
            if col == 0:
                ax.set_ylabel(ylabel)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT + "/scaling.png", dpi=200)
    print(f"wrote {OUT}/scaling.png")


def plot_cores():
    table = read_table(OUT + "/cores.tsv")
    sweep = table[table["method"] == "sweep"].sort_values("workers")
    pairwise = table[table["method"] == "naive"].sort_values("workers")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
    left.plot(sweep["workers"], sweep["seconds"], marker="o", label="Single BWT, parallel sweep")
    left.plot(pairwise["workers"], pairwise["seconds"], marker="o", label="One BWT per pair, in parallel")
    left.set_title("Whole computation")
    left.legend()
    right.plot(sweep["workers"], sweep["sweep_seconds"], marker="o")
    right.set_title("The sweep alone, without building the BWT")
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(sweep["workers"], sweep["workers"])
        ax.set_xlabel("Processes")
        ax.set_ylabel("Seconds")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT + "/cores.png", dpi=200)
    print(f"wrote {OUT}/cores.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true", help="only redraw the figures from the saved tables")
    args = parser.parse_args()
    if not args.plot:
        scaling()
        cores()
    plot_scaling()
    plot_cores()
