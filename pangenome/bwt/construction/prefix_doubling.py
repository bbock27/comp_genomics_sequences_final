"""Prefix doubling: sort suffixes by their first 1, 2, 4, 8, ... characters.

This was our first builder and it is the simplest. Round 0 ranks every suffix
by as many leading characters as fit in one 64-bit key. Each later round
sorts the pairs (rank of the suffix, rank of the suffix k characters further
on), which orders the suffixes by twice as many characters as the round
before. It stops when every suffix has a rank of its own.

Each round is one numpy sort of the whole array. The number of rounds is the
logarithm of the longest stretch two suffixes share, so the more similar the
genomes are, the more rounds and the more time it takes.

The text and the two output arrays are described in pangenome.bwt.text.
"""

import numpy as np

from ..text import LIMIT, bwt_from_suffix_array


def suffix_ranks(sym, doc):
    """Rank of every suffix (the inverse suffix array), by prefix doubling.

    Round 0 ranks suffixes by their first w characters at once (as many as fit
    in 64 bits), then each round doubles the compared length with one sort.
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
    """Suffix array of the collection text (see pangenome.bwt.text)."""
    rank = suffix_ranks(sym, doc)
    width = np.int32 if len(sym) <= LIMIT else np.int64
    sa = np.empty(len(sym), dtype=width)
    sa[rank] = np.arange(len(sym), dtype=width)
    return sa


def bwt_prefix_doubling(text):
    """The BWT of the collection (a text.Bwt), read off the suffix array."""
    return bwt_from_suffix_array(text, suffix_array_prefix_doubling(text.sym, text.sequence))
