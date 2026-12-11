"""The two ways the BWT is kept, as numba functions. The index classes that use
them are in fm_index.py.

A BWT is kept so that rank(c, i), the number of character c in the first i
rows, is fast.

plain        the BWT at one byte per row, with a checkpoint every STEP rows
             that says how many of each symbol came before
             (checkpoints, rank_plain)
run_length   one byte per run of equal characters, in blocks of BLOCK rows
             (encode_runs, rank_runs)

Counts are 32-bit integers for a BWT shorter than 2^32 rows and 64-bit
otherwise.
"""

import numpy as np
from numba import njit

STEP = 64  # rows between occ checkpoints of a plain BWT


@njit(cache=True)
def checkpoints(bwt, occ, step):
    """Fill occ[b, c] = number of c in bwt[: b * step]."""
    n = len(bwt)
    running = np.zeros(5, dtype=occ.dtype)
    for i in range(n):
        if i % step == 0:
            occ[i // step, :] = running
        running[bwt[i]] += 1
    if n % step == 0:
        occ[n // step, :] = running


def count_type(bwt):
    """uint32 if that can count the rows of this BWT, otherwise int64."""
    return np.uint32 if len(bwt) < 2**32 else np.int64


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


BLOCK = 256     # rows per block of a run-length BWT
MAX_LENGTH = 32  # longest run one byte can hold


@njit(cache=True)
def encode_runs(bwt, start, occ, block):
    """The run bytes of the BWT; fills start and occ (see RunLengthBwt)."""
    n = len(bwt)
    pieces = 0
    i = 0
    while i < n:
        limit = min(n, (i // block + 1) * block, i + MAX_LENGTH)
        j = i + 1
        while j < limit and bwt[j] == bwt[i]:
            j += 1
        pieces += 1
        i = j
    runs = np.empty(pieces, dtype=np.uint8)
    running = np.zeros(5, dtype=occ.dtype)
    k = 0
    i = 0
    while i < n:
        if i % block == 0:
            start[i // block] = k
            occ[i // block, :] = running
        c = bwt[i]
        limit = min(n, (i // block + 1) * block, i + MAX_LENGTH)
        j = i + 1
        while j < limit and bwt[j] == c:
            j += 1
        runs[k] = c | ((j - i - 1) << 3)
        running[c] += j - i
        k += 1
        i = j
    if n % block == 0:
        start[n // block] = k
        occ[n // block, :] = running
    return runs


@njit(cache=True)
def rank_runs(store, c, i):
    """Number of c in the first i rows of the BWT; store is (runs, start, occ, block)."""
    runs, start, occ, block = store
    b = i // block
    count = np.int64(occ[b, c])
    row = b * block
    k = np.int64(start[b])
    while row < i:
        byte = runs[k]
        length = (byte >> 3) + 1
        if (byte & 7) == c:
            count += min(length, i - row)
        row += length
        k += 1
    return count
