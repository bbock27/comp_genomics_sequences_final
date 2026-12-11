"""Step 3: build the BWT by inserting one character at a time, without a suffix array.

    python flat/steps/3_insertion.py          # 100 kb collections, about 10 s
    python flat/steps/3_insertion.py --full   # 4 and 16 genomes of 4.6 Mb

SA-IS (step 2) is fast but holds the whole suffix array while it works. This
builder never sorts a suffix. ropebwt and ropebwt2 work this way, and so does
BCR (Bauer, Cox and Rosone 2013), which inserts one character of every
sequence per round. The BWT is grown, and the BWT built so far says where the
next character goes.

Sequences are added in order, each from its last base to its first. Sequence
number k starts at row k, because its terminator is the k-th and terminator
suffixes come first, in sequence order. Then repeat:

    insert the next base c at the current row; that row is the suffix that
    follows c. The suffix one base longer, which starts with c, belongs at

        row = (rows that start with a terminator)
            + (bases smaller than c in the BWT)
            + (number of c above the row just written)

    which is the usual LF step, computed on the unfinished BWT.

Once the first base of the sequence is in, a terminator is written at the row
it leads to and the sequence is finished. Every insertion needs "how many c
above row i" on a BWT that keeps changing, so the BWT lives in a structure
that can both count and insert quickly.

The rows are held in blocks of up to BLOCK characters. A block that fills up
is split in two. Blocks are grouped FANOUT at a time, and a Fenwick tree over
the groups keeps running totals of rows and of each character. To insert at a
row: walk down the Fenwick tree to the group, step through at most FANOUT
blocks to the block, count c in the part of the block above the row, and
shift the rest of the block down by one. The document array is kept in a
second set of blocks that is shifted the same way.

Memory is the BWT itself plus the slack of half-full blocks, and how similar
the genomes are makes no difference. The cost is that every one of the n
characters pays for a search and a shift, where SA-IS pays for a few
sequential passes. ropebwt stores each block run-length encoded, so its
blocks hold far more of a repetitive collection. The blocks here are plain
bytes.

The collections are the ones of steps 1 and 2 (each genome indexed with its
reverse complement):

    unrelated   16 random genomes of 100 kb
    0.1%, 1%    16 ALF genomes of 100 kb at that divergence (data/alf_small)
    identical   16 copies of one of those genomes
    full ...    ALF genomes of 4.6 Mb (data/alf), only with --full

Every collection is measured in a process of its own (this script started
again with --collection NAME), so that the peak memory belongs to that build
alone. The time is taken after numba has compiled and covers the build only.
One core, one run.

Writes flat/results/steps/3_insertion.tsv, one row per collection. A run
replaces the rows of the collections it ran and keeps the others.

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
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # flat/, where bwt.py and data.py are

import bwt
from data import load_collection, peak_memory, random_genomes, saved_rows, write_table

TABLE = "flat/results/steps/3_insertion.tsv"
SEED = 447
SMALL = ["unrelated", "0.1%", "1%", "identical"]
FULL = ["full 1%, 4 genomes", "full 1%, 16 genomes", "full 0.1%, 16 genomes"]
FOLDERS = {"0.1%": ("data/alf_small/d0.001", 16), "1%": ("data/alf_small/d0.01", 16),
           "full 1%, 4 genomes": ("data/alf/d0.01", 4), "full 1%, 8 genomes": ("data/alf/d0.01", 8),
           "full 1%, 16 genomes": ("data/alf/d0.01", 16), "full 0.1%, 16 genomes": ("data/alf/d0.001", 16)}
BLOCK = 1024  # characters a block can hold
FANOUT = 64   # blocks in a group
TINY = ["ACGTACGTTGCA", "ACGTTCGTTGCA", "TTGACA"]  # numba compiles on these before anything is timed


# ============================================================ the builder

@njit(cache=True)
def _insert_all(sym, sequence, both_strands, block, fanout, bwt, doc):
    """Fill bwt and doc for the collection text sym (0 = terminator)."""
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


def build_bwt_insertion(genomes):
    """The BWT and document array of the collection, both strands, in the
    form bwt.build_bwt returns them."""
    sym, sequence = bwt.encode_text(genomes, True)
    built = np.empty(len(sym), dtype=np.uint8)
    doc = np.empty(len(sym), dtype=sequence.dtype)
    _insert_all(sym, sequence, True, BLOCK, FANOUT, built, doc)
    return built, doc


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
    parser = argparse.ArgumentParser(description="Time and memory of the insertion BWT builder.")
    parser.add_argument("--full", action="store_true", help="run the 4.6 Mb collections instead of the 100 kb ones")
    parser.add_argument("--collection", help="measure this one collection and print its row (the script calls itself)")
    args = parser.parse_args()
    if args.collection:
        print(json.dumps(measure(args.collection)))
    else:
        run(FULL if args.full else SMALL)
