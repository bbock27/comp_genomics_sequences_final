"""Pairwise genome similarity from BWT run counts: naive version, in parallel.

Same measures and output files as the naive method. Every pair
of genomes still gets its own BWT, but the pairs are independent of each
other, so a pool of worker processes builds several at once.

Each task carries the text of its own pair, so a worker holds one pair and
its working arrays, whatever the size of the collection.

Usage:
    python -m pangenome.bwt.similarity --method naive_parallel --collection data/alf_small/d0.01 --workers 8
"""

from __future__ import annotations

import multiprocessing
import sys

import numpy as np

from ..construction import builder as get_builder
from ..text import count_runs
from .measures import measures

def _count_pair(task: tuple) -> tuple[int, int, int]:
    """Runs in the BWT of genomes a and b (or of genome a alone when a == b)."""
    a, b, texts, both_strands, builder = task
    return a, b, count_runs(get_builder(builder)(texts, both_strands)[0])


def _tasks(genomes: list[str], both_strands: bool, builder: str):
    """One task per pair, carrying everything a worker needs for it."""
    for a in range(len(genomes)):
        for b in range(a, len(genomes)):
            texts = [genomes[a]] if a == b else [genomes[a], genomes[b]]
            yield a, b, texts, both_strands, builder


def similarity_naive_parallel(genomes: list[str], workers: int, progress: bool = False,
                              both_strands: bool = True, builder: str = "prefix_doubling") -> dict:
    """Run counts, lengths, r/n, and normalised distance for every pair."""
    d = len(genomes)
    total = d * (d + 1) // 2
    runs = np.zeros((d, d), dtype=np.int64)
    with multiprocessing.Pool(max(1, min(workers, total))) as pool:
        results = pool.imap_unordered(_count_pair, _tasks(genomes, both_strands, builder))
        for done, (a, b, r) in enumerate(results, 1):
            runs[a, b] = runs[b, a] = r
            if progress and done % 20 == 0:
                print(f"  {done}/{total} BWTs", file=sys.stderr, flush=True)
    return measures(runs, genomes, both_strands)
