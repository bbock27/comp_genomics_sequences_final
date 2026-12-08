"""Step 4: save the index to a file and load it again.

Problem. Up to here the index exists only in the process that built it, so
every session that assigns reads pays for construction first: 13 s and 3.9 GB
at the baseline for 16 genomes of 4.6 Mb, against well under a second for the
searches themselves. ropebwt3 builds once and loads a file afterwards.

Change. save() writes the BWT, the document array, the occ checkpoints, and
the C array to one uncompressed .npz file; load() reads them back without
building or counting anything.
A process that loads an index needs memory for the index only, not for the
suffix array that made it.

    index = StoredIndex.build(genomes)
    index.save("collection.npz")
    index = StoredIndex.load("collection.npz")

Still no suffix array and no positions: the file holds exactly what the index
holds in memory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .narrow_occ import NarrowOccIndex

FORMAT = 1


class StoredIndex(NarrowOccIndex):
    """NarrowOccIndex that can be written to and read from a file."""

    def __init__(self, bwt: np.ndarray, doc: np.ndarray, num_genomes: int, both_strands: bool,
                 occ: np.ndarray | None = None, first: np.ndarray | None = None):
        if occ is None or first is None:
            super().__init__(bwt, doc, num_genomes, both_strands)
            return
        self.bwt = bwt
        self.doc = doc
        self.num_genomes = num_genomes
        self.both_strands = both_strands
        self.first = first
        self.occ = occ

    def save(self, path: str | Path) -> Path:
        """Write the index to path (".npz" is added if missing). Returns the file written."""
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_name(path.name + ".npz")
        with open(path, "wb") as fh:
            np.savez(fh, bwt=self.bwt, doc=self.doc, occ=self.occ, first=self.first,
                     meta=np.array([FORMAT, self.num_genomes, int(self.both_strands)], dtype=np.int64))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "StoredIndex":
        with np.load(path) as data:
            meta = data["meta"]
            if int(meta[0]) != FORMAT:
                raise ValueError(f"{path}: index format {int(meta[0])}, expected {FORMAT}")
            return cls(data["bwt"], data["doc"], int(meta[1]), bool(meta[2]), data["occ"], data["first"])
