"""Prefix doubling: sort suffixes by their first 1, 2, 4, 8, ... characters.

The first builder of the project, and the simplest. Round 0 ranks every
suffix by as many leading characters as fit in one 64-bit key. Each later
round sorts the pairs (rank of the suffix, rank of the suffix k characters
further on), which orders the suffixes by twice as many characters as the
round before. It stops when every suffix has a rank of its own.

Each round is one sort of the whole array, done by numpy, and the number of
rounds is the logarithm of the longest stretch two suffixes share: more
rounds, and so more time, the more similar the genomes are.

The text and the two output arrays are described in pangenome.bwt.text.
"""

from __future__ import annotations

import numpy as np

from ..text import encode, genome_of



def suffix_ranks(sym: np.ndarray, doc: np.ndarray) -> np.ndarray:
    """Rank of every suffix (the inverse suffix array), by prefix doubling.

    Round 0 ranks suffixes by their first w characters at once (as many as fit
    in 64 bits), then each round doubles the compared length with one sort.
    """
    n = len(sym)
    d = int(doc.max()) + 1
    # sort codes: 0 = past the end, 1..d = terminator of genome 0..d-1, then A, C, G, T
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



def build_bwt(genomes: list[str], both_strands: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return (bwt, doc) for the collection; see the module docstring."""
    sym, doc = encode(genomes, both_strands)
    rank = suffix_ranks(sym, doc)
    sa = np.empty(len(sym), dtype=np.int64)
    sa[rank] = np.arange(len(sym), dtype=np.int64)
    del rank
    # The character before position 0 wraps to the last terminator, and the
    # character before any other genome start is a terminator too: both are '$'.
    return sym[sa - 1], genome_of(doc[sa], both_strands)
