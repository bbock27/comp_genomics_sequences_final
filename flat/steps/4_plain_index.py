"""Step 4: the baseline index, the BWT kept at one byte per row.

    python flat/steps/4_plain_index.py          # 100 kb collections, a few seconds
    python flat/steps/4_plain_index.py --full   # 4, 8 and 16 genomes of 4.6 Mb at 1% divergence

With construction fast enough (steps 1 to 3), the question became what the
index keeps. This is the simplest answer:

    bwt         one uint8 per row (0 for '$', 1-4 for A, C, G, T)
    occ[b, c]   a checkpoint every STEP = 64 rows: the number of c in the
                first b * STEP rows
    doc         the genome of every row (the document array)
    first       the C array

rank(c, i), the number of c in the first i rows, is one checkpoint lookup
plus at most STEP - 1 characters of the BWT. Backward search and read voting
are the loops of flat/bwt.py with this rank in place of the run-length one.
Every array is as narrow as the collection allows (the very first version
used 64-bit integers everywhere and was four times this size).

For each collection the script builds the index (SA-IS from bwt.py, then the
checkpoints), adds up the bytes it keeps, and times the assignment of 5,000
reads of 150 bases, once without errors and once with 1% errors. It then
checks that every read is assigned to the same genomes as by bwt.assign, the
final index of step 5. The collections (each genome indexed with its reverse
complement):

    unrelated   16 random genomes of 100 kb
    0.1%, 1%    16 ALF genomes of 100 kb at that divergence (data/alf_small)
    identical   16 copies of one of those genomes
    full ...    ALF genomes of 4.6 Mb (data/alf), only with --full

Every collection is measured in a process of its own (this script started
again with --collection NAME), so that the peak memory belongs to that build
alone. Times are taken after numba has compiled. One core, one run.

Writes flat/results/steps/4_plain_index.tsv, one row per collection. A run
replaces the rows of the collections it ran and keeps the others.

    symbols, runs          length of the BWT and its number of runs
    build_seconds          SA-IS plus the checkpoints
    peak_rss_bytes         peak resident memory of the process right after the
                           build, which includes Python, numba and the genomes
    index_bytes            everything the index keeps
    bwt_bytes, doc_bytes   the part of it that is the BWT with its checkpoints,
                           and the part that is the document array
    search_seconds_...     assigning the 5,000 reads
    same_as_final          whether both read sets get the assignments of bwt.assign
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # flat/, where bwt.py and data.py are

import bwt
from data import (cut_reads, joined, load_collection, peak_memory, random_genomes, rng_for, saved_rows, symbols,
                  top_voted, write_table)

TABLE = "flat/results/steps/4_plain_index.tsv"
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


# ============================================================ the plain BWT and its rank

@njit(cache=True)
def checkpoints(bwt, occ, step):
    """Fill occ[b, c] = number of c in bwt[: b * step]."""
    n = len(bwt)
    running = np.zeros(5, dtype=occ.dtype)
    for i in range(n):
        if i % step == 0:
            occ[i // step, :] = running
        running[bwt[i]] += 1
    if n % step == 0:
        occ[n // step, :] = running


@njit(cache=True)
def rank_plain(store, c, i):
    """Number of c in bwt[:i]; store is (bwt, occ, step)."""
    bwt, occ, step = store
    block = i // step
    count = np.int64(occ[block, c])
    for j in range(block * step, i):
        if bwt[j] == c:
            count += 1
    return count


def build_plain_index(genomes):
    """The baseline index of a list of ACGT strings, both strands. Returns
    (store, doc, first): store is (bwt, occ, STEP) as rank_plain reads it,
    doc the document array and first the C array, with first[5] = rows."""
    built, doc = bwt.build_bwt(genomes)
    counts = np.bincount(built, minlength=5).astype(np.int64)
    first = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    # counts are 32-bit if that can count the rows of this BWT
    occ = np.zeros((len(built) // STEP + 1, 5), dtype=np.uint32 if len(built) < 2**32 else np.int64)
    checkpoints(built, occ, STEP)
    return (built, occ, STEP), doc, first


# ============================================================ search and read voting
#
# The loops of bwt.py (_extend, _vote, _vote_all) with rank_plain as the rank.

@njit(cache=True)
def extend(store, first, c, lo, hi):
    """The row range after putting character c in front of the pattern."""
    return first[c] + rank_plain(store, c, lo), first[c] + rank_plain(store, c, hi)


@njit(cache=True)
def vote(store, first, doc, pattern, min_length, votes, seen, stamp):
    """Add the votes of one read to votes[genome]; see "Read voting" in bwt.py.

    seen[g] == stamp marks genomes already counted for the current piece.
    Returns (bases in pieces that voted, next unused stamp).
    """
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
    """Votes for every read. codes holds all reads end to end; read i is
    codes[offsets[i]:offsets[i + 1]]."""
    reads = len(offsets) - 1
    votes = np.zeros((reads, d), dtype=np.int64)
    matched = np.zeros(reads, dtype=np.int64)
    seen = np.zeros(d, dtype=np.int64)
    stamp = 0
    for i in range(reads):
        matched[i], stamp = vote(store, first, doc, codes[offsets[i]:offsets[i + 1]], min_length,
                                 votes[i], seen, stamp)
    return votes, matched


def assign_plain(index, reads, num_genomes, min_length):
    """For each read, the sorted list of genomes that tie for the most votes.
    index is what build_plain_index returns."""
    store, doc, first = index
    codes, offsets = joined(reads, symbols)
    return top_voted(vote_all(store, first, doc, codes, offsets, num_genomes, min_length)[0])


# ============================================================ measuring

def genomes_of(name):
    """The genomes of a collection, by its name in the table."""
    if name == "unrelated":
        return random_genomes(100_000, 16, SEED)
    if name == "identical":
        return load_collection("data/alf_small/d0.01", 1) * 16
    folder, count = FOLDERS[name]
    return load_collection(folder, count)


def sample_reads(genomes, error_rate):
    """NUM_READS reads of READ_LENGTH bases from uniformly chosen positions of
    the genomes, either strand, with substitution errors. The same genomes
    and error rate give the same reads, in step 5 too."""
    rng = rng_for(SEED, "read_assignment", "ropebwt3_comparison", len(genomes), error_rate)
    return cut_reads(genomes, rng, NUM_READS, READ_LENGTH, error_rate)[0]


def measure(name):
    """Build and use the index of one collection. Returns its row of the table."""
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

    final = bwt.index_from_bwt(built, doc, len(genomes))  # the run-length index of step 5, from the same BWT
    row["same_as_final"] = all(got == bwt.assign(final, reads, MIN_LENGTH) for got, reads in zip(assigned, read_sets))
    return row


def run(names):
    """Measure every collection in a process of its own and write the table."""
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
