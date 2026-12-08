"""Step 3: occ checkpoints in 32-bit counts.

Problem. Every 64 rows the index stores how many of each of the five symbols
came before, as 64-bit integers: 40 bytes per 64 rows, 93 MB for 149 million
rows. After steps 1 and 2 that is a quarter of what the index keeps.

Change. A count never exceeds the length of the BWT, so below 2^32 rows 32
bits are enough: 20 bytes per 64 rows. Counting is unchanged. Longer BWTs are
refused: use an earlier step for those.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .baseline import STEP
from .sais32 import Sais32Index


@njit(cache=True)
def checkpoints32(bwt, step):
    """occ[b, c] = number of c in bwt[: b * step], as uint32."""
    n = len(bwt)
    occ = np.zeros((n // step + 1, 5), dtype=np.uint32)
    running = np.zeros(5, dtype=np.uint32)
    for i in range(n):
        if i % step == 0:
            occ[i // step, :] = running
        running[bwt[i]] += 1
    if n % step == 0:
        occ[n // step, :] = running
    return occ


class NarrowOccIndex(Sais32Index):
    """Sais32Index with 32-bit occ checkpoints."""

    @staticmethod
    def checkpoints(bwt: np.ndarray) -> np.ndarray:
        if len(bwt) >= 2**32:
            raise ValueError(f"BWT of {len(bwt):,} rows is too long for 32-bit counts")
        return checkpoints32(bwt, STEP)
