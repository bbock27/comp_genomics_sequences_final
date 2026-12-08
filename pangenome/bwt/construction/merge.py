"""Build one small BWT per genome and merge them (Holt and McMillan 2014).

Why try it. Every suffix-array method needs the whole collection's suffix
array in memory at once, several bytes per character. Merging never does:
each genome is indexed on its own (its two strands together, with the 32-bit
SA-IS), and two finished BWTs are combined using nothing but the BWTs and one
bit per row. ropebwt3 offers a merge for the same reason.

The merge. The merged BWT is the rows of A and the rows of B interleaved, so
all that has to be found is which of the two each merged row comes from: the
interleave, one bit per row. Start from "all of A, then all of B", which is
the right order if suffixes are compared on zero characters. Then repeat:

    walk the rows in the current order; the row's BWT character c says the
    suffix one position to the left starts with c, so drop the row's bit at
    the next free place in the block of suffixes that start with c.

If the order was right for the first k characters of every suffix, it is now
right for k + 1. When a pass changes nothing, the interleave is final. The
block of suffixes that start with a terminator is not derived this way: the
terminators are ordered by sequence, and all of A's sequences come before
B's, so that block is always A's rows, then B's.

The cost. Each pass is one cheap sweep over all rows, but the number of
passes depends on the genomes. A pass only fixes order one character deeper,
so a suffix of B that belongs before a suffix of A it shares k characters
with needs k passes to get there. Unrelated genomes share 20-odd characters
at most. Two genomes of the same species share stretches of thousands of
characters between one difference and the next, so merging them takes
thousands of passes. (Identical copies are the exception: their suffixes tie
all the way to the terminators, A's go first, and that is the order the merge
starts from.) So the method that needs the least memory needs the most time
on genomes that are similar but not the same, which is what a pangenome is.

Genomes are merged in a balanced tree: neighbours first, then pairs of pairs,
so that the big merges are few. PASSES records how many passes each merge of
the last build took.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .sais32 import build_bwt_sais32

PASSES: list[tuple[int, int]] = []  # (rows merged, passes) for each merge of the last build


@njit(cache=True)
def _interleave(bwt_a, bwt_b, max_passes):
    """Return (interleave, passes): interleave[i] is 0 if merged row i comes
    from A and 1 if from B. passes is -1 if max_passes were not enough."""
    na, nb = len(bwt_a), len(bwt_b)
    n = na + nb
    counts = np.zeros(5, dtype=np.int64)
    for i in range(na):
        counts[bwt_a[i]] += 1
    terminators_a = counts[0]
    for i in range(nb):
        counts[bwt_b[i]] += 1
    first = np.zeros(5, dtype=np.int64)
    for c in range(1, 5):
        first[c] = first[c - 1] + counts[c - 1]
    current = np.zeros(n, dtype=np.uint8)
    current[na:] = 1
    following = np.zeros(n, dtype=np.uint8)
    cursor = np.empty(5, dtype=np.int64)
    passes = 0
    while passes < max_passes:
        passes += 1
        cursor[:] = first
        following[:terminators_a] = 0  # the terminator block: A's sequences, then B's
        following[terminators_a:counts[0]] = 1
        a = 0
        b = 0
        for i in range(n):
            if current[i] == 0:
                c = bwt_a[a]
                a += 1
            else:
                c = bwt_b[b]
                b += 1
            if c != 0:
                following[cursor[c]] = current[i]
                cursor[c] += 1
        same = True
        for i in range(n):
            if following[i] != current[i]:
                same = False
                break
        current, following = following, current
        if same:
            return current, passes
    return current, -1


@njit(cache=True)
def _weave(interleave, a, b, out):
    ia = 0
    ib = 0
    for i in range(len(interleave)):
        if interleave[i] == 0:
            out[i] = a[ia]
            ia += 1
        else:
            out[i] = b[ib]
            ib += 1


def merge_bwts(bwt_a: np.ndarray, doc_a: np.ndarray, bwt_b: np.ndarray, doc_b: np.ndarray,
               max_passes: int = 2**62) -> tuple[np.ndarray, np.ndarray, int]:
    """Merge the BWT of collection A with that of collection B, whose
    sequences all come after A's. Returns (bwt, doc, passes)."""
    interleave, passes = _interleave(bwt_a, bwt_b, max_passes)
    if passes < 0:
        raise RuntimeError(f"merge not finished after {max_passes} passes")
    bwt = np.empty(len(interleave), dtype=np.uint8)
    doc = np.empty(len(interleave), dtype=doc_a.dtype)
    _weave(interleave, bwt_a, bwt_b, bwt)
    _weave(interleave, doc_a, doc_b, doc)
    return bwt, doc, passes


def build_bwt_merge(genomes: list[str], both_strands: bool = False,
                    max_passes: int = 2**62) -> tuple[np.ndarray, np.ndarray]:
    """Return (bwt, doc) for the collection; same output as every builder in pangenome.bwt.construction."""
    PASSES.clear()
    dtype = np.uint8 if len(genomes) <= 256 else np.uint16
    parts = []
    for g, genome in enumerate(genomes):
        bwt, _doc = build_bwt_sais32([genome], both_strands)
        parts.append((bwt, np.full(len(bwt), g, dtype=dtype)))
    while len(parts) > 1:
        merged = []
        for i in range(0, len(parts) - 1, 2):
            bwt, doc, passes = merge_bwts(*parts[i], *parts[i + 1], max_passes)
            PASSES.append((len(bwt), passes))
            merged.append((bwt, doc))
        if len(parts) % 2:
            merged.append(parts[-1])
        parts = merged
    return parts[0]
