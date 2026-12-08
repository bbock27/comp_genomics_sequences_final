"""The baseline index: the BWT, the document array, and two tables for counting.

C[c]      number of BWT characters smaller than c. Rows C[c] .. C[c+1]-1 hold
          the suffixes that start with c.
occ       occ[b, c] = number of c in the first b * STEP rows of the BWT, so
          rank(c, i), the number of c in bwt[:i], is one table lookup plus at
          most STEP - 1 characters of the BWT.

With both strands indexed (the default) a pattern is found on whichever
strand it occurs, and doc names the genome either way. How the tables are
used is in pangenome.bwt.index.search.

This is the starting point of the steps in pangenome.bwt.index. It is written
so that each later step changes one thing: which builder makes the BWT
(builder), how the document array is kept (document_array), or how the
checkpoints are kept (checkpoints).
"""

from __future__ import annotations

import numpy as np
from numba import njit

from ..construction.sais import build_bwt_sais
from .search import Queries

STEP = 64  # rows between occ checkpoints


@njit(cache=True)
def checkpoints(bwt, step):
    """occ[b, c] = number of c in bwt[: b * step]."""
    n = len(bwt)
    occ = np.zeros((n // step + 1, 5), dtype=np.int64)
    running = np.zeros(5, dtype=np.int64)
    for i in range(n):
        if i % step == 0:
            occ[i // step, :] = running
        running[bwt[i]] += 1
    if n % step == 0:
        occ[n // step, :] = running
    return occ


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


class FMIndex(Queries):
    """The BWT of a collection with what backward search needs."""

    rank = staticmethod(rank_plain)
    builder = staticmethod(build_bwt_sais)  # (genomes, both_strands) -> (bwt, doc)

    def __init__(self, bwt: np.ndarray, doc: np.ndarray, num_genomes: int, both_strands: bool):
        self.bwt = bwt
        self.doc = self.document_array(doc)
        self.num_genomes = num_genomes
        self.both_strands = both_strands
        counts = np.bincount(bwt, minlength=5).astype(np.int64)
        self.first = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)  # first[c] = C[c]; first[5] = rows
        self.occ = self.checkpoints(bwt)

    @staticmethod
    def document_array(doc: np.ndarray) -> np.ndarray:
        return doc.astype(np.int64)

    @staticmethod
    def checkpoints(bwt: np.ndarray) -> np.ndarray:
        return checkpoints(bwt, STEP)

    @classmethod
    def build(cls, genomes: list[str], both_strands: bool = True) -> "FMIndex":
        bwt, doc = cls.builder(genomes, both_strands)
        return cls(bwt, doc, len(genomes), both_strands)

    def store(self) -> tuple:
        return self.bwt, self.occ, STEP
