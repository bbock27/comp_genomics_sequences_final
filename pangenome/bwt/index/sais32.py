"""Step 2: build the suffix array in 32-bit integers.

Problem. The baseline builds its BWT with pangenome.bwt.construction.sais,
which keeps the text, the suffix array, and its table of names as 64-bit
integers. Building the index of 149 million characters peaked at 3.9 GB, 26
bytes per character; ropebwt3 needed 5.5.

Change. Use pangenome.bwt.construction.sais32, the same algorithm with every
array at 4 bytes per entry. The index it produces is identical; only the
construction is cheaper. Texts of 2^31 characters or more are refused: use an
earlier step for those.
"""

from __future__ import annotations

from ..construction.sais32 import build_bwt_sais32
from .narrow_doc import NarrowDocIndex


class Sais32Index(NarrowDocIndex):
    """NarrowDocIndex built with the 32-bit suffix array."""

    builder = staticmethod(build_bwt_sais32)
