"""Version 3: build the BWT by inserting one character at a time without a suffix array.

    python pangenome/versions/3_insertion.py          # 100 kb collections, about 10 s
    python pangenome/versions/3_insertion.py --full   # 4 and 16 genomes of 4.6 Mb

"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # pangenome/, where bwt.py and data.py are

import bwt
from data import load_collection, peak_memory, random_genomes, saved_rows, write_table

TABLE = "pangenome/results/versions/3_insertion.tsv"
SEED = 447
SMALL = ["unrelated", "0.1%", "1%", "identical"]
FULL = ["full 1%, 4 genomes", "full 1%, 16 genomes", "full 0.1%, 16 genomes"]
FOLDERS = {"0.1%": ("data/alf_small/d0.001", 16), "1%": ("data/alf_small/d0.01", 16),
           "full 1%, 4 genomes": ("data/alf/d0.01", 4), "full 1%, 8 genomes": ("data/alf/d0.01", 8),
           "full 1%, 16 genomes": ("data/alf/d0.01", 16), "full 0.1%, 16 genomes": ("data/alf/d0.001", 16)}
BLOCK = 1024  # characters a block can hold
FANOUT = 64   # blocks in a group
TINY = ["ACGTACGTTGCA", "ACGTTCGTTGCA", "TTGACA"]  # numba compiles on these before anything is timed


# Fill bwt and doc for the collection text sym (0 = terminator).
@njit(cache=True)
def _insert_all(sym, sequence, both_strands, block, fanout, bwt, doc):
    n = len(sym)
    max_blocks = n // (block // 2) + 4
    data = np.empty((max_blocks, block), dtype=np.uint8)
    docs = np.empty((max_blocks, block), dtype=doc.dtype)
    size = np.zeros(max_blocks, dtype=np.int64)
    count = np.zeros((max_blocks, 5), dtype=np.int64)  # count[b, c]: c in block b
    blocks = 1

    max_groups = max_blocks // (fanout // 2) + 4
    members = np.empty((max_groups, fanout), dtype=np.int64)  # the blocks of a group, in order
    members[0, 0] = 0
    member_count = np.zeros(max_groups, dtype=np.int64)
    member_count[0] = 1
    group_size = np.zeros(max_groups, dtype=np.int64)
    group_count = np.zeros((max_groups, 5), dtype=np.int64)
    order = np.zeros(max_groups, dtype=np.int64)  # the groups, in row order
    groups = 1
    tree_size = np.zeros(max_groups + 1, dtype=np.int64)        # Fenwick trees over order
    tree_count = np.zeros((5, max_groups + 1), dtype=np.int64)
    top = 1  # largest power of two <= groups
    total = np.zeros(5, dtype=np.int64)

    k = 0      # sequence being added
    start = 0  # its first position in sym
    for end in range(n):
        if sym[end] != 0:
            continue
        genome = sequence[end] >> 1 if both_strands else sequence[end]
        row = k
        i = end - 1
        while True:
            c = sym[i] if i >= start else 0

            # find the group, then the block, that holds the row; above = c in the rows above it
            t = 0
            left = row
            step = top
            while step > 0:
                if t + step <= groups and tree_size[t + step] < left:
                    t += step
                    left -= tree_size[t]
                step >>= 1
            above = 0
            q = t
            while q > 0:
                above += tree_count[c, q]
                q -= q & (-q)
            g = order[t]
            m = 0
            b = members[g, 0]
            while left > size[b]:
                left -= size[b]
                above += count[b, c]
                m += 1
                b = members[g, m]
            line = data[b]
            for x in range(left):
                if line[x] == c:
                    above += 1

            # write the character there
            doc_line = docs[b]
            for x in range(size[b], left, -1):
                line[x] = line[x - 1]
                doc_line[x] = doc_line[x - 1]
            line[left] = c
            doc_line[left] = genome
            size[b] += 1
            count[b, c] += 1
            group_size[g] += 1
            group_count[g, c] += 1
            total[c] += 1
            q = t + 1
            while q <= groups:
                tree_size[q] += 1
                tree_count[c, q] += 1
                q += q & (-q)

            if size[b] == block:  # split the block; the new one goes right after it in the group
                new = blocks
                blocks += 1
                half = block // 2
                for x in range(half, block):
                    data[new, x - half] = line[x]
                    docs[new, x - half] = doc_line[x]
                    count[new, line[x]] += 1
                    count[b, line[x]] -= 1
                size[new] = block - half
                size[b] = half
                for x in range(member_count[g], m + 1, -1):
                    members[g, x] = members[g, x - 1]
                members[g, m + 1] = new
                member_count[g] += 1
                if member_count[g] == fanout:  # split the group too, and rebuild the trees
                    new_group = groups
                    half = fanout // 2
                    for x in range(half, fanout):
                        moved = members[g, x]
                        members[new_group, x - half] = moved
                        group_size[new_group] += size[moved]
                        group_size[g] -= size[moved]
                        for s in range(5):
                            group_count[new_group, s] += count[moved, s]
                            group_count[g, s] -= count[moved, s]
                    member_count[new_group] = fanout - half
                    member_count[g] = half
                    for x in range(groups, t + 1, -1):
                        order[x] = order[x - 1]
                    order[t + 1] = new_group
                    groups += 1
                    for q in range(1, groups + 1):
                        tree_size[q] = group_size[order[q - 1]]
                        for s in range(5):
                            tree_count[s, q] = group_count[order[q - 1], s]
                    for q in range(1, groups + 1):
                        parent = q + (q & (-q))
                        if parent <= groups:
                            tree_size[parent] += tree_size[q]
                            for s in range(5):
                                tree_count[s, parent] += tree_count[s, q]
                    while top * 2 <= groups:
                        top *= 2

            if i < start:  # that was the terminator before the first base, so the sequence is done
                break
            row = k + 1 + above  # LF: terminator rows, smaller bases, then the c's above
            for smaller in range(1, c):
                row += total[smaller]
            i -= 1
        k += 1
        start = end + 1

    out = 0
    for t in range(groups):
        g = order[t]
        for m in range(member_count[g]):
            b = members[g, m]
            for x in range(size[b]):
                bwt[out] = data[b, x]
                doc[out] = docs[b, x]
                out += 1


# The same (bwt, doc) as bwt.build_bwt returns, both strands.
def build_bwt_insertion(genomes):
    sym, sequence = bwt.encode_text(genomes, True)
    built = np.empty(len(sym), dtype=np.uint8)
    doc = np.empty(len(sym), dtype=sequence.dtype)
    _insert_all(sym, sequence, True, BLOCK, FANOUT, built, doc)
    return built, doc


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
    build_bwt_insertion(TINY)
    bwt.build_bwt(TINY)
    genomes = genomes_of(name)
    start = time.perf_counter()
    built, doc = build_bwt_insertion(genomes)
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
    parser = argparse.ArgumentParser(description="Time and memory of the insertion BWT builder.")
    parser.add_argument("--full", action="store_true", help="run the 4.6 Mb collections instead of the 100 kb ones")
    parser.add_argument("--collection", help="measure this one collection and print its row (the script calls itself)")
    args = parser.parse_args()
    if args.collection:
        print(json.dumps(measure(args.collection)))
    else:
        run(FULL if args.full else SMALL)
