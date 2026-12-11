"""Time and memory of each way to compute genome similarity, and how much more cores help.

    python flat/similarity_cost.py          # about 10 minutes, up to 2 GB
    python flat/similarity_cost.py --plot   # only redraw the figures

Four ways to get the similarity of every pair of a collection, on both strands:

    debruijn         the colored de Bruijn graph (dictionary, k = 31)
    bwt_sweep_sais   one BWT of the whole collection built by SA-IS, then one
                     pass over its rows (what bwt.py does)
    bwt_sweep        the same with the BWT built by prefix doubling, our first
                     builder
    bwt_pairwise     a separate BWT for every pair (prefix doubling), our
                     first method

The three BWT ways give the same run counts, so only their cost differs. The
prefix-doubling builder, the one-BWT-per-pair method and the sweep on several
cores are not part of bwt.py. They are only measured here, so they are in
this file.

scaling   Two sweeps on ALF genomes at 1% divergence, all on one core. One
          varies the genome length (50 kb to 800 kb) with 8 genomes, the other
          the number of genomes (2 to 32) of 100 kb. Every point is run once
          for the time and once under tracemalloc for the peak memory
          allocated (peak_bytes). The genomes are kept under
          data/alf_experiments/ and a missing collection is simulated first.
cores     On the 16 genomes of data/alf_small/d0.01: the sweep on 1, 2, 4, ...
          numba threads and the pairwise method on as many processes, up to
          every core of the machine. Both use prefix doubling. The single BWT
          is built once (that part is serial) and reused for every sweep, so
          for the sweep rows seconds = build_seconds + sweep_seconds. Every
          result is checked against the run counts of the one-core sweep.

Writes flat/results/similarity_cost/scaling.tsv, cores.tsv, scaling.png and cores.png.
"""

import argparse
import multiprocessing
import os
import time
from pathlib import Path

import matplotlib
import numba
import numpy as np
from numba import njit, prange

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import bwt
import debruijn
from data import find_run, load_collection, read_table, time_and_memory, write_table

OUT = "flat/results/similarity_cost"
SEED = 447
K = debruijn.DEFAULT_K
SIZE_SWEEP = [50_000, 100_000, 200_000, 400_000, 800_000]  # genome length, 8 genomes
COUNT_SWEEP = [2, 4, 8, 16, 32]  # genomes of 100 kb
CORES_COLLECTION = "data/alf_small/d0.01"

LABELS = {"debruijn": "Colored de Bruijn graph", "bwt_sweep_sais": "Single BWT (SA-IS) + sweep",
          "bwt_sweep": "Single BWT (prefix doubling) + sweep", "bwt_pairwise": "One BWT per pair (prefix doubling)"}


def alf_run(length, species, divergence, seed=SEED):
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


# ============================================================ prefix doubling
#
# Our first BWT builder and the simplest: sort the suffixes by their first
# 1, 2, 4, 8, ... characters. Round 0 ranks every suffix by as many leading
# characters as fit in one 64-bit key. Each later round sorts the pairs (rank
# of the suffix, rank of the suffix k characters further on), which orders the
# suffixes by twice as many characters as the round before. It stops when
# every suffix has a rank of its own.
#
# Each round is one numpy sort of the whole array. The number of rounds is the
# logarithm of the longest stretch two suffixes share, so the more similar the
# genomes are, the more rounds and the more time it takes.

def suffix_ranks(sym, doc):
    """Rank of every suffix (the inverse suffix array), by prefix doubling.
    sym and doc are the text and the sequence of every position, as
    bwt.encode_text returns them.

    Round 0 ranks suffixes by their first w characters at once (as many as fit
    in 64 bits), then each round doubles the compared length with one sort.
    """
    n = len(sym)
    d = int(doc.max()) + 1
    # sort codes: 0 = past the end, 1..d = terminator of sequence 0..d-1, then A, C, G, T
    code = np.where(sym == 0, doc.astype(np.int64) + 1, sym.astype(np.int64) + d).astype(np.uint64)
    base = d + 5
    w = 1
    while base ** (w + 1) < 2**63:
        w += 1
    key = np.zeros(n, dtype=np.uint64)
    for j in range(w):
        key *= np.uint64(base)
        if j < n:
            key[: n - j] += code[j:]
    del code
    rank = np.unique(key, return_inverse=True)[1].astype(np.int64)
    del key

    k = w
    while int(rank.max()) < n - 1:  # until every suffix has its own rank
        combined = rank * (n + 1)
        if k < n:
            combined[: n - k] += rank[k:] + 1  # second half of the 2k-prefix; 0 if past the end
        order = np.argsort(combined)
        combined = combined[order]
        rank[order[0]] = 0
        rank[order[1:]] = np.cumsum(combined[1:] != combined[:-1])
        k *= 2
    return rank


def bwt_prefix_doubling(sym, sequence):
    """The BWT and document array of a both-strand text (bwt.encode_text),
    built by prefix doubling. The same two arrays as bwt.build_bwt returns."""
    rank = suffix_ranks(sym, sequence)
    width = np.int32 if len(sym) <= bwt.LIMIT else np.int64
    sa = np.empty(len(sym), dtype=width)
    sa[rank] = np.arange(len(sym), dtype=width)
    doc = sequence[sa] >> 1  # two sequences per genome
    sa -= 1  # the character before each suffix; position -1 is the last terminator
    return sym[sa], doc


# ============================================================ one BWT per pair
#
# Our first method: build the BWT of every pair of genomes separately and
# count its runs. A collection of d genomes needs d (d - 1) / 2 BWTs of two
# genomes each, plus d of one genome for the diagonal.

def subset_text(sym, genomes):
    """The both-strand text of only these genomes, cut from the text of the
    whole collection. Same result as bwt.encode_text on those genomes, without
    encoding the strings again."""
    ends = np.flatnonzero(sym == 0) + 1  # one past each terminator
    starts = np.concatenate([[0], ends[:-1]])
    count = len(genomes) * 2
    pieces, labels = [], []
    for i, g in enumerate(genomes):
        for strand in range(2):
            s = g * 2 + strand
            pieces.append(sym[starts[s]:ends[s]])
            labels.append(np.full(ends[s] - starts[s], i * 2 + strand,
                                  dtype=np.uint8 if count <= 256 else np.uint16))
    return np.concatenate(pieces), np.concatenate(labels)


def pair_tasks(sym, num_genomes):
    """One task per pair, and one per single genome for the diagonal. Each
    carries the encoded text of its pair, so a worker needs nothing else."""
    for a in range(num_genomes):
        for b in range(a, num_genomes):
            yield a, b, subset_text(sym, [a] if a == b else [a, b])


def count_pair(task):
    """Runs in the BWT of genomes a and b (or of genome a alone when a == b)."""
    a, b, (sym, sequence) = task
    return a, b, bwt.count_runs(bwt_prefix_doubling(sym, sequence)[0])


def runs_one_bwt_per_pair(genomes, workers=1):
    """The same matrix as bwt.pairwise_runs, from a separate BWT for every
    pair. With workers > 1 the BWTs are built in that many processes."""
    d = len(genomes)
    total = d * (d + 1) // 2
    runs = np.zeros((d, d), dtype=np.int64)
    sym, _sequence = bwt.encode_text(genomes)  # encoded once; every pair is cut from it
    tasks = pair_tasks(sym, d)
    pool = multiprocessing.Pool(min(workers, total)) if workers > 1 else None
    results = map(count_pair, tasks) if pool is None else pool.imap_unordered(count_pair, tasks)
    for a, b, r in results:
        runs[a, b] = runs[b, a] = r
    if pool is not None:
        pool.terminate()
    return runs


# ============================================================ the sweep on several cores
#
# The rows of the BWT are cut into chunks. A chunk only needs to know where
# each genome was last seen before its first row, which one serial pass
# records. After that the chunks are counted independently.

@njit(cache=True)
def _boundary_state(bwt, doc, d, bounds):
    """For each chunk start, the row and character where every genome was last
    seen before it (-1 if not yet seen)."""
    chunks = len(bounds) - 1
    rows = np.full((chunks, d), -1, dtype=np.int64)
    chars = np.zeros((chunks, d), dtype=np.uint8)
    last_row = np.full(d, -1, dtype=np.int64)
    last_chr = np.zeros(d, dtype=np.uint8)
    for c in range(chunks):
        rows[c, :] = last_row
        chars[c, :] = last_chr
        for i in range(bounds[c], bounds[c + 1]):
            last_row[doc[i]] = i
            last_chr[doc[i]] = bwt[i]
    return rows, chars


@njit(parallel=True, cache=True)
def _pair_runs_parallel(bwt, doc, d, bounds, start_rows, start_chars):
    """The counting loop of bwt._pair_runs, run on every chunk in parallel.
    Each chunk starts from the state that _boundary_state recorded for it."""
    chunks = len(bounds) - 1
    partial = np.zeros((chunks, d, d), dtype=np.int64)
    for c in prange(chunks):
        runs = np.zeros((d, d), dtype=np.int64)
        last_row = start_rows[c].copy()
        last_chr = start_chars[c].copy()
        for i in range(bounds[c], bounds[c + 1]):
            g = doc[i]
            ch = bwt[i]
            own_row = last_row[g]
            own_chr = last_chr[g]
            for h in range(d):
                if last_row[h] > own_row:
                    prev_row, prev_chr = last_row[h], last_chr[h]
                else:
                    prev_row, prev_chr = own_row, own_chr
                if prev_row < 0 or prev_chr != ch:
                    runs[g, h] += 1
            last_row[g] = i
            last_chr[g] = ch
        partial[c] = runs
    return partial.sum(axis=0)


def pairwise_runs(plain, doc, d, workers=1):
    """bwt.pairwise_runs on the given number of cores: the symmetric matrix
    R with R[a, b] = runs in the BWT of genomes a and b, R[a, a] = runs in
    the BWT of genome a alone."""
    if workers == 1:
        return bwt.pairwise_runs(plain, doc, d)
    doc = doc.astype(np.int64)
    numba.set_num_threads(max(1, min(workers, numba.config.NUMBA_NUM_THREADS)))
    chunks = max(1, min(workers * 4, len(plain)))  # a few chunks per core evens out the load
    bounds = np.linspace(0, len(plain), chunks + 1).astype(np.int64)
    part = _pair_runs_parallel(plain, doc, d, bounds, *_boundary_state(plain, doc, d, bounds))
    total = part + part.T
    np.fill_diagonal(total, np.diag(part))
    return total


# ============================================================ the four ways, each from genomes to distances

def debruijn_way(genomes):
    return debruijn.distances(debruijn.build_graph(genomes, K))


def bwt_sweep_sais(genomes):
    plain, doc = bwt.build_bwt(genomes)
    return bwt.run_distance(bwt.pairwise_runs(plain, doc, len(genomes)))


def bwt_sweep(genomes):
    plain, doc = bwt_prefix_doubling(*bwt.encode_text(genomes))
    return bwt.run_distance(bwt.pairwise_runs(plain, doc, len(genomes)))


def bwt_pairwise(genomes):
    return bwt.run_distance(runs_one_bwt_per_pair(genomes))


WAYS = [("debruijn", debruijn_way), ("bwt_sweep_sais", bwt_sweep_sais), ("bwt_sweep", bwt_sweep),
        ("bwt_pairwise", bwt_pairwise)]


# ============================================================ the two experiments

def scaling():
    points = [("size", length, 8) for length in SIZE_SWEEP] + [("count", 100_000, count) for count in COUNT_SWEEP]
    tiny = load_collection(alf_run(2000, 3, 0.01))
    for _method, compute in WAYS:  # numba compiles here, so not inside a timed run
        compute(tiny)
    rows = []
    for sweep, length, count in points:
        genomes = load_collection(alf_run(length, count, 0.01))
        for method, compute in WAYS:
            seconds, peak = time_and_memory(compute, genomes)
            rows.append({"sweep": sweep, "label": length if sweep == "size" else count, "genome_length": length,
                         "num_genomes": count, "divergence": 0.01, "method": method, "seconds": round(seconds, 3),
                         "peak_bytes": peak})
            print(f"scaling  {sweep}  {length} bases x {count}  {method:14s}  {seconds:8.2f} s  "
                  f"{peak / 1e6:8.1f} MB", flush=True)
        write_table(OUT + "/scaling.tsv", rows)


def cores():
    genomes = load_collection(CORES_COLLECTION)
    d = len(genomes)
    workers = [w for w in [2, 4, 8, 16, 32, 64] if w < os.cpu_count()] + [os.cpu_count()]

    tiny, tiny_doc = bwt_prefix_doubling(*bwt.encode_text(["ACGTACGT", "ACGTTCGT", "TTGACA"]))
    pairwise_runs(tiny, tiny_doc, 3)  # numba compiles here
    pairwise_runs(tiny, tiny_doc, 3, 2)

    rows = []
    start = time.perf_counter()
    plain, doc = bwt_prefix_doubling(*bwt.encode_text(genomes))
    build = time.perf_counter() - start

    expected = pairwise_runs(plain, doc, d)
    for w in [1] + workers:
        start = time.perf_counter()
        runs = pairwise_runs(plain, doc, d, w)
        sweep = time.perf_counter() - start
        assert np.array_equal(runs, expected)
        rows.append({"method": "sweep", "workers": w, "seconds": round(build + sweep, 3),
                     "build_seconds": round(build, 3), "sweep_seconds": round(sweep, 3)})
        print(f"cores  sweep on {w} workers  {sweep:.3f} s (build {build:.2f} s)", flush=True)

    for w in [1] + workers:
        start = time.perf_counter()
        runs = runs_one_bwt_per_pair(genomes, w)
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
            for method, _compute in WAYS:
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
    plt.close(fig)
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
    plt.close(fig)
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
