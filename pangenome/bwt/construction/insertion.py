"""Build the BWT by inserting one character at a time.

This is the family ropebwt and ropebwt2 belong to (and BCR, Bauer, Cox and
Rosone 2013, which inserts a character of every sequence per round). No
suffix is ever sorted: the BWT is grown, and the BWT built so far says where
the next character goes.

One sequence. Sequences are added in order, each from its last base to its
first. Sequence number k starts at row k: its terminator is the k-th, and
terminator suffixes come first, in sequence order. Then repeat:

    insert the next base c at the current row; that row is the suffix that
    follows c. The suffix one base longer, which starts with c, belongs at

        row = (rows that start with a terminator)
            + (bases smaller than c in the BWT)
            + (number of c above the row just written)

    which is the usual LF step, computed on the unfinished BWT.

After the first base, a terminator is written at the last row. Every
insertion needs "how many c above row i" on a BWT that keeps changing, so
the BWT lives in a structure that can do both quickly.

The structure. The rows are held in blocks of up to BLOCK characters. A block
that fills up is split in two. Blocks are grouped FANOUT at a time, and a
Fenwick tree over the groups keeps running totals of rows and of each
character. To insert at a row: walk down the Fenwick tree to the group, step
through at most FANOUT blocks to the block, count c in the part of the block
above the row, and shift the rest of the block down by one. The document
array is kept in a second set of blocks that is shifted the same way.

What it offers. Memory is the BWT itself, with the slack of half-full blocks:
no suffix array at any point. The similarity of the genomes makes no
difference. And it is the only builder here that can add a genome to a BWT
that already exists. The cost is that every one of the n characters pays for
a search and a shift, where SA-IS pays a few sequential passes.

(ropebwt stores each block run-length encoded, which makes blocks hold far
more of a repetitive collection; these blocks are plain bytes.)
"""

from __future__ import annotations

import numpy as np
from numba import njit

from ..text import encode

BLOCK = 1024  # characters a block can hold
FANOUT = 64   # blocks in a group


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

            if i < start:  # that was the terminator before the first base: the sequence is in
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


def build_bwt_insertion(genomes: list[str], both_strands: bool = False, block: int = BLOCK,
                        fanout: int = FANOUT) -> tuple[np.ndarray, np.ndarray]:
    """Return (bwt, doc) for the collection; same output as every builder in pangenome.bwt.construction."""
    if block < 4 or fanout < 4:
        raise ValueError("block and fanout must be at least 4")
    sym, sequence = encode(genomes, both_strands)
    bwt = np.empty(len(sym), dtype=np.uint8)
    doc = np.empty(len(sym), dtype=sequence.dtype)
    _insert_all(sym, sequence, both_strands, block, fanout, bwt, doc)
    return bwt, doc
