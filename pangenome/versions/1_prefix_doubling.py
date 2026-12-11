"""Version 1: build the BWT by prefix doubling.

    python pangenome/versions/1_prefix_doubling.py          # 100 kb collections, about 20 s
    python pangenome/versions/1_prefix_doubling.py --full   # 4 and 16 genomes of 4.6 Mb (16 need 8 GB)

"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # pangenome/, where bwt.py and data.py are

import bwt
from data import load_collection, peak_memory, random_genomes, saved_rows, write_table

TABLE = "pangenome/results/versions/1_prefix_doubling.tsv"
SEED = 447
SMALL = ["unrelated", "0.1%", "1%", "identical"]
FULL = ["full 1%, 4 genomes", "full 1%, 16 genomes"]
FOLDERS = {"0.1%": ("data/alf_small/d0.001", 16), "1%": ("data/alf_small/d0.01", 16),
           "full 1%, 4 genomes": ("data/alf/d0.01", 4), "full 1%, 8 genomes": ("data/alf/d0.01", 8),
           "full 1%, 16 genomes": ("data/alf/d0.01", 16), "full 0.1%, 16 genomes": ("data/alf/d0.001", 16)}
TINY = ["ACGTACGTTGCA", "ACGTTCGTTGCA", "TTGACA"]  # numba compiles on these before anything is timed


# Rank of every suffix (the inverse suffix array), by prefix doubling.
# sym and doc are the two arrays bwt.encode_text returns.
def suffix_ranks(sym, doc):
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
    rank = suffix_ranks(sym, doc)
    width = np.int32 if len(sym) <= bwt.LIMIT else np.int64
    sa = np.empty(len(sym), dtype=width)
    sa[rank] = np.arange(len(sym), dtype=width)
    return sa


# The same (bwt, doc) as bwt.build_bwt returns, both strands.
def build_bwt_prefix_doubling(genomes):
    sym, sequence = bwt.encode_text(genomes, True)
    sa = suffix_array_prefix_doubling(sym, sequence)
    doc = sequence[sa] >> 1
    sa -= 1  # the character before each suffix; position -1 wraps to the last terminator
    return sym[sa], doc


def genomes_of(name):
    if name == "unrelated":
        return random_genomes(100_000, 16, SEED)
    if name == "identical":
        return load_collection("data/alf_small/d0.01", 1) * 16
    folder, count = FOLDERS[name]
    return load_collection(folder, count)


def digest(built, doc):
    sha = hashlib.sha256(built.tobytes())
    sha.update(doc.astype(np.int64).tobytes())
    return sha.hexdigest()


# Build one collection once. Returns its row of the table.
def measure(name):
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


# Measure every collection in a process of its own and write the table.
def run(names):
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
