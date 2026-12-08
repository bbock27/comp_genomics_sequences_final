"""Pairwise genome similarity from BWT run counts: the naive version.

Same measures and output files as pangenome.bwt.similarity, computed the direct
way: for every pair of genomes, build the BWT of just those two and count its
runs. With d genomes that is d single-genome BWTs plus d(d-1)/2 two-genome
BWTs, so the cost grows with the square of the number of genomes, where the
other version builds one BWT of the whole collection.

It exists as a baseline for timing and as an independent check: both versions
must produce identical run counts.

Usage:
    python -m pangenome.bwt.similarity --method naive --collection data/alf_small/d0.01
"""

from __future__ import annotations

import sys

import numpy as np

from ..construction import builder as get_builder
from ..text import count_runs
from .measures import measures


def similarity_naive(genomes: list[str], progress: bool = False, both_strands: bool = True,
                     builder: str = "prefix_doubling") -> dict:
    """Run counts, lengths, r/n, and normalised distance for every pair."""
    build_bwt = get_builder(builder)
    d = len(genomes)
    runs = np.zeros((d, d), dtype=np.int64)
    for a in range(d):
        runs[a, a] = count_runs(build_bwt([genomes[a]], both_strands)[0])
    done = 0
    for a in range(d):
        for b in range(a + 1, d):
            runs[a, b] = runs[b, a] = count_runs(build_bwt([genomes[a], genomes[b]], both_strands)[0])
            done += 1
            if progress and done % 10 == 0:
                print(f"  {done}/{d * (d - 1) // 2} pairs", file=sys.stderr, flush=True)
    return measures(runs, genomes, both_strands)
