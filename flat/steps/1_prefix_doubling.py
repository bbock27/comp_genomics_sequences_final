"""Step 1: build the BWT by prefix doubling, our first and simplest builder.

    python flat/steps/1_prefix_doubling.py          # 100 kb collections, about 20 s
    python flat/steps/1_prefix_doubling.py --full   # 4 genomes of 4.6 Mb

Round 0 ranks every suffix by as many leading characters as fit in one 64-bit
key. Each later round sorts the pairs (rank of the suffix, rank of the suffix
k characters further on), which orders the suffixes by twice as many
characters as the round before. It stops when every suffix has a rank of its
own, and the BWT and document array are read off the suffix array.

Each round is one numpy sort of the whole array. The number of rounds is the
logarithm of the longest stretch two suffixes share, so the more similar the
genomes are, the more rounds and the more time it takes. That is what this
script shows: it times the build on collections that share more or less
sequence (each genome indexed with its reverse complement):

    unrelated   16 random genomes of 100 kb
    0.1%, 1%    16 ALF genomes of 100 kb at that divergence (data/alf_small)
    identical   16 copies of one of those genomes
    full ...    ALF genomes of 4.6 Mb (data/alf), only with --full

With --full only the 4-genome collection is run. Prefix doubling keeps several
64-bit arrays per character, too much for 16 GB at 149 million characters.

Every collection is measured in a process of its own (this script started
again with --collection NAME), so that the peak memory belongs to that build
alone. The time is taken after numba has compiled and covers the build only.
One core, one run.

Writes flat/results/steps/1_prefix_doubling.tsv, one row per collection. A
run replaces the rows of the collections it ran and keeps the others.

    symbols          length of the BWT (both strands, with terminators)
    seconds          the build
    peak_rss_bytes   peak resident memory of the process right after the build,
                     which includes Python, numba and the genome strings
    same_as_sais     whether the BWT and document array are the same as the
                     ones bwt.build_bwt (SA-IS) gives, compared by sha256
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # flat/, where bwt.py and data.py are

import bwt
from data import load_collection, peak_memory, random_genomes, saved_rows, write_table

TABLE = "flat/results/steps/1_prefix_doubling.tsv"
SEED = 447
SMALL = ["unrelated", "0.1%", "1%", "identical"]
FULL = ["full 1%, 4 genomes"]
FOLDERS = {"0.1%": ("data/alf_small/d0.001", 16), "1%": ("data/alf_small/d0.01", 16),
           "full 1%, 4 genomes": ("data/alf/d0.01", 4), "full 1%, 8 genomes": ("data/alf/d0.01", 8),
           "full 1%, 16 genomes": ("data/alf/d0.01", 16), "full 0.1%, 16 genomes": ("data/alf/d0.001", 16)}
TINY = ["ACGTACGTTGCA", "ACGTTCGTTGCA", "TTGACA"]  # numba compiles on these before anything is timed


# ============================================================ the builder

def suffix_ranks(sym, doc):
    """Rank of every suffix (the inverse suffix array), by prefix doubling.

    Round 0 ranks suffixes by their first w characters at once (as many as fit
    in 64 bits), then each round doubles the compared length with one sort.
    sym and doc are the two arrays bwt.encode_text returns.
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


def suffix_array_prefix_doubling(sym, doc):
    """Suffix array of the collection text."""
    rank = suffix_ranks(sym, doc)
    width = np.int32 if len(sym) <= bwt.LIMIT else np.int64
    sa = np.empty(len(sym), dtype=width)
    sa[rank] = np.arange(len(sym), dtype=width)
    return sa


def build_bwt_prefix_doubling(genomes):
    """The BWT and document array of the collection, both strands, in the
    form bwt.build_bwt returns them."""
    sym, sequence = bwt.encode_text(genomes, True)
    sa = suffix_array_prefix_doubling(sym, sequence)
    doc = sequence[sa] >> 1
    sa -= 1  # the character before each suffix; position -1 wraps to the last terminator
    return sym[sa], doc


# ============================================================ measuring

def genomes_of(name):
    """The genomes of a collection, by its name in the table."""
    if name == "unrelated":
        return random_genomes(100_000, 16, SEED)
    if name == "identical":
        return load_collection("data/alf_small/d0.01", 1) * 16
    folder, count = FOLDERS[name]
    return load_collection(folder, count)


def digest(built, doc):
    """One sha256 of a BWT and its document array."""
    sha = hashlib.sha256(built.tobytes())
    sha.update(doc.astype(np.int64).tobytes())
    return sha.hexdigest()


def measure(name):
    """Build one collection once. Returns its row of the table."""
    build_bwt_prefix_doubling(TINY)
    bwt.build_bwt(TINY)
    genomes = genomes_of(name)
    start = time.perf_counter()
    built, doc = build_bwt_prefix_doubling(genomes)
    seconds = time.perf_counter() - start
    peak = peak_memory()  # read before SA-IS runs for the check
    sha = digest(built, doc)
    return {"collection": name, "genomes": len(genomes), "symbols": len(built), "seconds": round(seconds, 2),
            "peak_rss_bytes": peak, "same_as_sais": sha == digest(*bwt.build_bwt(genomes)), "sha256": sha}


def run(names):
    """Measure every collection in a process of its own and write the table."""
    rows = [row for row in saved_rows(TABLE) if row["collection"] not in names]  # keep the other collections
    for name in names:
        command = [sys.executable, __file__, *sys.argv[1:], "--collection", name]
        row = json.loads(subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True).stdout)
        rows.append(row)
        write_table(TABLE, rows)
        print(f"{name:22s} {row['genomes']:2d} genomes  {row['seconds']:7.2f} s  "
              f"peak {row['peak_rss_bytes'] / 1e6:6.0f} MB  same BWT as SA-IS: {row['same_as_sais']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Time and memory of the prefix-doubling BWT builder.")
    parser.add_argument("--full", action="store_true", help="run the 4.6 Mb collection instead of the 100 kb ones")
    parser.add_argument("--collection", help="measure this one collection and print its row (the script calls itself)")
    args = parser.parse_args()
    if args.collection:
        print(json.dumps(measure(args.collection)))
    else:
        run(FULL if args.full else SMALL)
