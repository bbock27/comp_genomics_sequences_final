"""Step 5: run-length encode the BWT.

Problem. After steps 1 to 4 the index of 16 genomes of 4.6 Mb is 344 MB:
BWT 149 MB, document array 149 MB, occ checkpoints 46 MB. ropebwt3 keeps the
same BWT in 22 MB, because it stores runs, not characters. The genomes of a
pangenome are near-copies of each other, so suffixes that share a long
context are mostly preceded by the same base: those 149 million characters
form only 13 million runs, 11 characters per run on average, and each genome
added makes the runs longer rather than more numerous.

Change. Store one byte per run: the character in the low 3 bits and the
length minus one in the high 5 bits, so a byte covers 1 to 32 equal
characters and a longer run takes several bytes.

Counting. rank(c, i), the number of c in the first i rows, used to be a
checkpoint plus a scan of up to 63 characters. Now the rows are cut into
blocks of BLOCK rows (256). For each block the index keeps

    start[b]    where the block's first run byte is
    occ[b, c]   the number of c in all rows before the block

and a run never crosses from one block into the next (it is split there, at
most one extra byte per block). rank reads the block's counts and then walks
the block's run bytes up to row i: about 23 bytes on average for this
collection instead of 32 characters, and fewer as runs get longer.

Backward search and the voting are the shared ones of
pangenome.bwt.index.search, given the new rank.

What this step does not shrink. The document array still has one entry per
row. Run-length encoding does not help it: among suffixes that share a
context the genomes come in no particular order, and in this collection the
document array changes value at 147 of every 148.5 million rows. It is now
most of the index.

The plain BWT is not kept. The bwt property decodes it again when something
needs the characters themselves (the tests, and the comparison with
ropebwt3).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numba import njit

from ..construction.sais32 import build_bwt_sais32
from .search import Queries

BLOCK = 256     # rows per block
MAX_LENGTH = 32  # longest run one byte can hold
FORMAT = 2


@njit(cache=True)
def encode_runs(bwt, block):
    """Return (runs, start, occ) for the BWT; see the module docstring."""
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
    blocks = n // block + 1
    runs = np.empty(pieces, dtype=np.uint8)
    start = np.zeros(blocks, dtype=np.uint32)
    occ = np.zeros((blocks, 5), dtype=np.uint32)
    running = np.zeros(5, dtype=np.uint32)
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
    return runs, start, occ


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


class RunLengthIndex(Queries):
    """The index with a run-length encoded BWT.

    It keeps the gains of the steps before it (narrow document array, 32-bit
    builder and counts, a file format) but shares no storage with them, so it
    stands beside them, not on top.
    """

    rank = staticmethod(rank_runs)
    builder = staticmethod(build_bwt_sais32)

    def __init__(self, bwt: np.ndarray, doc: np.ndarray, num_genomes: int, both_strands: bool):
        if len(bwt) >= 2**32:
            raise ValueError(f"BWT of {len(bwt):,} rows is too long for 32-bit counts")
        counts = np.bincount(bwt, minlength=5).astype(np.int64)
        first = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)  # first[c] = C[c]; first[5] = rows
        runs, start, occ = encode_runs(bwt, BLOCK)
        self._set(runs, start, occ, first, doc, num_genomes, both_strands)

    @classmethod
    def build(cls, genomes: list[str], both_strands: bool = True) -> "RunLengthIndex":
        bwt, doc = cls.builder(genomes, both_strands)
        return cls(bwt, doc, len(genomes), both_strands)

    def _set(self, runs, start, occ, first, doc, num_genomes: int, both_strands: bool) -> None:
        self.runs = runs
        self.start = start
        self.occ = occ
        self.first = first
        self.doc = doc
        self.num_genomes = num_genomes
        self.both_strands = both_strands

    @property
    def bwt(self) -> np.ndarray:
        """The plain BWT, decoded from the runs (a full-size array: for checking only)."""
        return np.repeat(self.runs & 7, (self.runs >> 3).astype(np.int64) + 1)

    def num_runs(self) -> int:
        """Runs of equal characters in the BWT (a run split over several bytes counts once)."""
        symbols = self.runs & 7
        return int(len(symbols) > 0) + int(np.count_nonzero(symbols[1:] != symbols[:-1]))

    def sizes(self) -> dict:
        """Bytes kept for each part of the index."""
        return {"bwt_bytes": int(self.runs.nbytes), "doc_bytes": int(self.doc.nbytes),
                "occ_bytes": int(self.occ.nbytes + self.start.nbytes)}

    def store(self) -> tuple:
        return self.runs, self.start, self.occ, BLOCK

    def save(self, path: str | Path) -> Path:
        """Write the index to path (".npz" is added if missing). Returns the file written."""
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_name(path.name + ".npz")
        with open(path, "wb") as fh:
            np.savez(fh, runs=self.runs, start=self.start, occ=self.occ, first=self.first, doc=self.doc,
                     meta=np.array([FORMAT, self.num_genomes, int(self.both_strands), BLOCK], dtype=np.int64))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "RunLengthIndex":
        with np.load(path) as data:
            meta = data["meta"]
            if int(meta[0]) != FORMAT or int(meta[3]) != BLOCK:
                raise ValueError(f"{path}: not a run-length index with blocks of {BLOCK} rows")
            index = cls.__new__(cls)
            index._set(data["runs"], data["start"], data["occ"], data["first"], data["doc"], int(meta[1]),
                       bool(meta[2]))
            return index
