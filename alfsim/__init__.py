"""Genome simulation with ALF (Dalquen et al., Mol. Biol. Evol. 2012).

This package drives the ALF stand-alone release and leaves its output exactly
as ALF wrote it. The older in-house simulator is kept, marked as old, in ``archive/old_simulator/``.

Modules
-------
alf     install ALF, build its root genome and parameter file, run it
ingest  read a run as ALF wrote it: genomes and true pairwise distances
cli     command-line entry point (python -m alfsim ...)
"""

__version__ = "0.1.0"
