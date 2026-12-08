"""Pairwise genome similarity from BWT run counts.

For genomes A and B, let n be the length of the two-genome collection and r
the number of runs in its BWT. Similar genomes put matching characters next
to each other in the BWT, so they add few runs:

    A and B identical   r(A,B) is about r(A)
    A and B unrelated   r(A,B) is about r(A) + r(B)

Two numbers are reported per pair (lower = more similar in both). pairs.tsv
also has n_over_r = n(A,B) / r(A,B), the average run length: the reciprocal
of r_over_n, so higher = more similar.

r_over_n   r(A,B) / n(A,B), the raw measure
distance   (r(A,B) - max(r(A), r(B))) / min(r(A), r(B))
           about 0 for identical genomes and about 1 for unrelated ones. It
           removes the part of r/n that only reflects how repetitive each
           genome is by itself.

Both strands. By default every genome is indexed together with its reverse
complement (see pangenome.bwt.text), so r(A) is the run count of A and its
reverse complement, r(A,B) that of all four sequences, and a genome compared
with a reverse-complemented or partly inverted relative still comes out
similar. --forward-only gives the earlier forward-strand numbers.

Method. One BWT is built for the whole collection. The BWT of any pair is
that BWT with the other genomes' rows deleted (see pangenome.bwt.text), so a single
pass over the rows yields the run count of every pair at once: for the row's
genome g and each other genome h, the previous row of the (g, h) pair is
whichever of g and h appeared most recently.

"""

from __future__ import annotations

import time

import numpy as np
from numba import njit

from ..construction import builder as get_builder
from .measures import measures


@njit(cache=True)
def _pair_runs(bwt, doc, d):
    """runs[g, h] = runs of the (g, h) BWT that begin at a row of genome g;
    runs[g, g] = runs of genome g alone."""
    runs = np.zeros((d, d), dtype=np.int64)
    last_row = np.full(d, -1, dtype=np.int64)
    last_chr = np.zeros(d, dtype=np.uint8)
    for i in range(len(bwt)):
        g = doc[i]
        c = bwt[i]
        own_row = last_row[g]
        own_chr = last_chr[g]
        for h in range(d):
            # previous row among genomes g and h
            if last_row[h] > own_row:
                prev_row, prev_chr = last_row[h], last_chr[h]
            else:
                prev_row, prev_chr = own_row, own_chr
            if prev_row < 0 or prev_chr != c:
                runs[g, h] += 1
        last_row[g] = i
        last_chr[g] = c
    return runs


def pairwise_runs(bwt: np.ndarray, doc: np.ndarray, d: int) -> np.ndarray:
    """Symmetric matrix R: R[a, b] = runs in the BWT of genomes a and b;
    R[a, a] = runs in the BWT of genome a alone."""
    part = _pair_runs(bwt, doc.astype(np.int64), d)
    total = part + part.T
    np.fill_diagonal(total, np.diag(part))
    return total


def similarity(genomes: list[str], both_strands: bool = True, builder: str = "prefix_doubling") -> dict:
    """Run counts, lengths, r/n, and normalised distance for every pair."""
    start = time.perf_counter()
    bwt, doc = get_builder(builder)(genomes, both_strands)
    built = time.perf_counter()
    runs = pairwise_runs(bwt, doc, len(genomes))
    swept = time.perf_counter()
    res = measures(runs, genomes, both_strands)
    res["collection_runs"] = int(np.count_nonzero(bwt[1:] != bwt[:-1]) + 1)
    res["collection_n"] = int(len(bwt))
    res["build_seconds"] = built - start
    res["sweep_seconds"] = swept - built
    return res
