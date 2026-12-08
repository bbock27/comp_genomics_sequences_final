"""Step 1: keep the document array at its natural width.

Problem. The document array says which genome each BWT row belongs to. The
builder already produces it at one byte per row (two for more than 256
sequences), but the baseline index widens it to 64-bit integers: 8 bytes per
row. For 16 genomes of 4.6 Mb on both strands that is 1.19 GB of a 1.43 GB
index, for values that never exceed 15.

Change. Do not widen it. Nothing else differs from the baseline: backward
search and voting read the array one value at a time and work with any
integer width.
"""

from __future__ import annotations

import numpy as np

from .baseline import FMIndex


class NarrowDocIndex(FMIndex):
    """FMIndex with the document array as the builder made it."""

    @staticmethod
    def document_array(doc: np.ndarray) -> np.ndarray:
        return doc
