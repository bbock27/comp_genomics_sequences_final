"""Genome against genome: pairwise similarity from BWT run counts.

The measure and the one-sweep method are described in .sweep. The same
numbers can be computed in several ways, kept side by side (--method), and
the BWT can be built by any builder of pangenome.bwt.construction (--builder):

    python -m pangenome.bwt.similarity --collection data/alf_small/d0.01
    python -m pangenome.bwt.similarity --collection data/alf/d0.01 --builder sais_compact
    python -m pangenome.bwt.similarity --collection data/alf_small/d0.01 --method naive_parallel --workers 8

Modules: sweep, parallel, naive, naive_parallel (one method each), measures
(run counts to r/n and distance, and the result files), cli (the command).
"""

from .measures import measures, write_results
from .naive import similarity_naive
from .naive_parallel import similarity_naive_parallel
from .parallel import pairwise_runs_parallel, similarity_parallel
from .sweep import pairwise_runs, similarity

__all__ = ["measures", "pairwise_runs", "pairwise_runs_parallel", "similarity", "similarity_naive",
           "similarity_naive_parallel", "similarity_parallel", "write_results"]
