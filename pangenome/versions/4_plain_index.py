"""Version 4: Normal BWT

    python pangenome/versions/4_plain_index.py          # 100 kb collections, a few seconds
    python pangenome/versions/4_plain_index.py --full   # 4, 8 and 16 genomes of 4.6 Mb at 1% divergence

    bwt         one uint8 per row (0 for '$', 1-4 for A, C, G, T)
    occ[b, c]   a checkpoint every STEP = 64 rows: the number of c in the first b * STEP rows
    doc         the genome of every row (the document array)
    first       the C array

"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # pangenome/, where bwt.py and data.py are

import bwt
from data import (cut_reads, joined, load_collection, peak_memory, random_genomes, rng_for, saved_rows, symbols,
                  top_voted, write_table)

TABLE = "pangenome/results/versions/4_plain_index.tsv"
SEED = 447
SMALL = ["unrelated", "0.1%", "1%", "identical"]
FULL = ["full 1%, 4 genomes", "full 1%, 8 genomes", "full 1%, 16 genomes"]
FOLDERS = {"0.1%": ("data/alf_small/d0.001", 16), "1%": ("data/alf_small/d0.01", 16),
           "full 1%, 4 genomes": ("data/alf/d0.01", 4), "full 1%, 8 genomes": ("data/alf/d0.01", 8),
           "full 1%, 16 genomes": ("data/alf/d0.01", 16), "full 0.1%, 16 genomes": ("data/alf/d0.001", 16)}
TINY = ["ACGTACGTTGCA", "ACGTTCGTTGCA", "TTGACA"]  # numba compiles on these before anything is timed
STEP = 64           # rows between checkpoints
NUM_READS = 5000
READ_LENGTH = 150
MIN_LENGTH = bwt.DEFAULT_MIN_LENGTH  # shortest matching piece of a read that votes
ERROR_RATES = [0.0, 0.01]


# Fill occ[b, c] = number of c in bwt[: b * step].
@njit(cache=True)
def checkpoints(bwt, occ, step):
    n = len(bwt)
    running = np.zeros(5, dtype=occ.dtype)
    for i in range(n):
        if i % step == 0:
            occ[i // step, :] = running
        running[bwt[i]] += 1
    if n % step == 0:
        occ[n // step, :] = running


# Number of c in bwt[:i]; store is (bwt, occ, step).
@njit(cache=True)
def rank_plain(store, c, i):
    bwt, occ, step = store
    block = i // step
    count = np.int64(occ[block, c])
    for j in range(block * step, i):
        if bwt[j] == c:
            count += 1
    return count


# The baseline index of a list of ACGT strings, both strands. Returns
# (store, doc, first): store is (bwt, occ, STEP) as rank_plain reads it,
# doc the document array and first the C array, with first[5] = rows.
def build_plain_index(genomes):
    built, doc = bwt.build_bwt(genomes)
    counts = np.bincount(built, minlength=5).astype(np.int64)
    first = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    # counts are 32-bit if that can count the rows of this BWT
    occ = np.zeros((len(built) // STEP + 1, 5), dtype=np.uint32 if len(built) < 2**32 else np.int64)
    checkpoints(built, occ, STEP)
    return (built, occ, STEP), doc, first


#
# The loops of bwt.py (_extend, _vote, _vote_all) with rank_plain as the rank.

@njit(cache=True)
def extend(store, first, c, lo, hi):
    return first[c] + rank_plain(store, c, lo), first[c] + rank_plain(store, c, hi)


@njit(cache=True)
def vote(store, first, doc, pattern, min_length, votes, seen, stamp):
    matched = 0
    end = len(pattern)  # the piece being grown is pattern[begin:end]
    while end > 0:
        lo, hi = 0, first[5]
        begin = end
        while begin > 0 and pattern[begin - 1] != 0:
            new_lo, new_hi = extend(store, first, pattern[begin - 1], lo, hi)
            if new_lo >= new_hi:
                break
            lo, hi = new_lo, new_hi
            begin -= 1
        length = end - begin
        if length >= min_length:
            matched += length
            stamp += 1
            for row in range(lo, hi):
                g = doc[row]
                if seen[g] != stamp:
                    seen[g] = stamp
                    votes[g] += length
        end = begin - 1  # skip the base that could not be added
    return matched, stamp


@njit(cache=True)
def vote_all(store, first, doc, codes, offsets, d, min_length):
    reads = len(offsets) - 1
    votes = np.zeros((reads, d), dtype=np.int64)
    matched = np.zeros(reads, dtype=np.int64)
    seen = np.zeros(d, dtype=np.int64)
    stamp = 0
    for i in range(reads):
        matched[i], stamp = vote(store, first, doc, codes[offsets[i]:offsets[i + 1]], min_length,
                                 votes[i], seen, stamp)
    return votes, matched


# For each read, the sorted genomes that tie for the most votes. index is what build_plain_index returns.
def assign_plain(index, reads, num_genomes, min_length):
    store, doc, first = index
    codes, offsets = joined(reads, symbols)
    return top_voted(vote_all(store, first, doc, codes, offsets, num_genomes, min_length)[0])


def genomes_of(name):
    if name == "unrelated":
        return random_genomes(100_000, 16, SEED)
    if name == "identical":
        return load_collection("data/alf_small/d0.01", 1) * 16
    folder, count = FOLDERS[name]
    return load_collection(folder, count)


# NUM_READS reads (sequences only), the same in versions 4 and 5 for the same genomes and error rate.
def sample_reads(genomes, error_rate):
    rng = rng_for(SEED, "read_assignment", "ropebwt3_comparison", len(genomes), error_rate)
    return cut_reads(genomes, rng, NUM_READS, READ_LENGTH, error_rate)[0]


# Build and use the index of one collection. Returns its row of the table.
def measure(name):
    assign_plain(build_plain_index(TINY), TINY, len(TINY), 4)
    bwt.assign(bwt.build_index(TINY), TINY, 4)
    genomes = genomes_of(name)
    start = time.perf_counter()
    index = build_plain_index(genomes)
    seconds = time.perf_counter() - start
    (built, occ, _step), doc, first = index
    row = {"collection": name, "genomes": len(genomes), "symbols": len(built), "runs": bwt.count_runs(built),
           "build_seconds": round(seconds, 2), "peak_rss_bytes": peak_memory(),
           "index_bytes": built.nbytes + occ.nbytes + doc.nbytes + first.nbytes,
           "bwt_bytes": built.nbytes + occ.nbytes, "doc_bytes": doc.nbytes}

    read_sets = [sample_reads(genomes, rate) for rate in ERROR_RATES]
    assigned = []
    for rate, reads in zip(ERROR_RATES, read_sets):
        start = time.perf_counter()
        assigned.append(assign_plain(index, reads, len(genomes), MIN_LENGTH))
        row[f"search_seconds_{rate:.0%}_errors"] = round(time.perf_counter() - start, 3)

    final = bwt.index_from_bwt(built, doc, len(genomes))  # the run-length index of version 5, from the same BWT
    row["same_as_final"] = all(got == bwt.assign(final, reads, MIN_LENGTH) for got, reads in zip(assigned, read_sets))
    return row


# Measure every collection in a process of its own and write the table.
def run(names):
    rows = [row for row in saved_rows(TABLE) if row["collection"] not in names]  # keep the other collections
    for name in names:
        command = [sys.executable, __file__, *sys.argv[1:], "--collection", name]
        row = json.loads(subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True).stdout)
        rows.append(row)
        write_table(TABLE, rows)
        print(f"{name:22s} {row['genomes']:2d} genomes  build {row['build_seconds']:6.2f} s  "
              f"index {row['index_bytes'] / 1e6:7.2f} MB  {NUM_READS} reads {row['search_seconds_0%_errors']:.3f} s, "
              f"with errors {row['search_seconds_1%_errors']:.3f} s  same as bwt.assign: {row['same_as_final']}",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Size and speed of the baseline index (plain BWT, checkpoints).")
    parser.add_argument("--full", action="store_true", help="run the 4.6 Mb collections instead of the 100 kb ones")
    parser.add_argument("--collection", help="measure this one collection and print its row (the script calls itself)")
    args = parser.parse_args()
    if args.collection:
        print(json.dumps(measure(args.collection)))
    else:
        run(FULL if args.full else SMALL)
