"""The BWT index for read assignment, one step at a time.

.baseline is the starting point. Each other module is one change to it, made
because of a measured gap to ropebwt3 (experiments.ropebwt3_comparison).
Every step keeps the gains of the ones before it and adds one thing, and
every step stays runnable: nothing is replaced. The search itself is the same
for all of them and lives in .search.

    name        module                          what changes
    baseline    .baseline                       (the starting point)
    narrow_doc  .narrow_doc                     document array at 1-2 bytes per row, not 8
    sais32      .sais32                         suffix array built in 32-bit integers, not 64
    narrow_occ  .narrow_occ                     occ checkpoints in 32-bit counts, not 64
    stored      .stored                         the index can be saved to a file and loaded
    run_length  .run_length                     BWT stored as runs, one byte per run, not per character

All steps give the same BWT, the same document array values, and the same
search results; only time, memory, and what is kept change.

    from pangenome.bwt.index import index_class
    index = index_class("sais32").build(genomes)

Measure any of them:

    python -m experiments.ropebwt3_comparison run --ropebwt3 PATH --steps baseline sais32
"""

from __future__ import annotations

from .baseline import FMIndex
from .narrow_doc import NarrowDocIndex
from .narrow_occ import NarrowOccIndex
from .sais32 import Sais32Index
from .run_length import RunLengthIndex
from .stored import StoredIndex

# in order: each step includes the ones before it
STEPS = {
    "baseline": FMIndex,
    "narrow_doc": NarrowDocIndex,
    "sais32": Sais32Index,
    "narrow_occ": NarrowOccIndex,
    "stored": StoredIndex,
    "run_length": RunLengthIndex,
}
LATEST = "run_length"


def index_class(step: str):
    if step not in STEPS:
        raise ValueError(f"unknown step {step!r}; choose from {', '.join(STEPS)}")
    return STEPS[step]
