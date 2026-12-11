"""Pairwise genome similarity from a colored de Bruijn graph.

The graph stores, for every k-mer of the collection, the set of genomes that
contain it. By default a k-mer and its reverse complement count as one node
(see graph.py). With both_strands=False only the forward strands are used.
Two genomes are similar when they share most of their k-mers. For genomes A
and B, with K(A) the set of distinct k-mers of A:

    similarity = |K(A) and K(B)| / |K(A) or K(B)|

This is the size of the intersection over the size of the union (the Jaccard
index). It is 1 for identical genomes and 0 when no k-mer is shared. The
distance of the pair is 1 - similarity.

How it is computed: one pass over the nodes groups them by color set, so each
distinct set of genomes is handled once no matter how many k-mers have it. A
set with c k-mers adds c to the count of every pair of genomes inside it.

"""

import time

import numpy as np

from . import DEFAULT_K


def color_patterns(colors):
    """Count the k-mers that have each distinct color set. Returns
    {genomes: count}, where genomes is a sorted tuple of genome numbers."""
    patterns = {}
    for members in colors.values():
        key = tuple(sorted(members))
        patterns[key] = patterns.get(key, 0) + 1
    return patterns


def shared_kmers(patterns, d):
    """Matrix S: S[a, b] = distinct k-mers in both genomes a and b;
    S[a, a] = distinct k-mers in genome a."""
    shared = np.zeros((d, d), dtype=np.int64)
    for members, count in patterns.items():
        index = np.array(members)
        shared[np.ix_(index, index)] += count
    return shared


def measures(shared):
    """From the matrix of shared k-mer counts, get the union of every pair and
    similarity = shared / union."""
    own = np.diag(shared)
    union = own[:, None] + own[None, :] - shared
    np.fill_diagonal(union, own)
    return {"shared": shared, "union": union, "similarity": shared / np.maximum(union, 1)}


def similarity_debruijn(genomes, k=DEFAULT_K, both_strands=True):
    """Shared k-mers, union and similarity for every pair. Also returns the
    number of nodes, the color patterns, and the build and compare times."""
    start = time.perf_counter()
    from .graph import DebruijnGraph  # graph.py imports this module
    table = DebruijnGraph.build(genomes, k, both_strands)
    built = time.perf_counter()
    patterns = table.patterns()
    res = measures(shared_kmers(patterns, len(genomes)))
    compared = time.perf_counter()
    res["nodes"] = len(table)
    res["patterns"] = patterns
    res["build_seconds"] = built - start
    res["compare_seconds"] = compared - built
    return res
