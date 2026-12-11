"""Colored de Bruijn graph of a genome collection
"""

import re
from dataclasses import dataclass

import numpy as np

from data import revcomp, top_voted

DEFAULT_K = 31
BASES_ONLY = re.compile("[ACGT]+")  # a stretch of the sequence without N or other characters


@dataclass
class Graph:
    """Make one with build_graph. Both dictionaries have the nodes as keys.

    colors   {k-mer: set of genomes that contain it}
    edges    {k-mer: set of k-mers it has an edge to}
    """

    colors: dict
    edges: dict
    k: int
    num_genomes: int
    both_strands: bool


# The k-mer or its reverse complement, whichever comes first alphabetically.
def canonical(kmer):
    return min(kmer, revcomp(kmer))


# Every k-mer of a sequence in order, in canonical form when both strands
# count. A window that holds anything but A, C, G, T is skipped.
def windows(sequence, k, both_strands):
    for stretch in BASES_ONLY.finditer(sequence):
        piece = stretch.group()
        last = len(piece) - k
        if not both_strands:
            for start in range(last + 1):
                yield piece[start : start + k]
            continue
        # reverse complement the piece once: the reverse complement of
        # piece[s : s + k] is reverse[last - s : last - s + k]
        reverse = revcomp(piece)
        for start in range(last + 1):
            yield min(piece[start : start + k], reverse[last - start : last - start + k])


def build_graph(genomes, k=DEFAULT_K, both_strands=True):
    if k < 1:
        raise ValueError("k must be at least 1")

    colors = {}
    edges = {}

    for genome_id, genome in enumerate(genomes):
        for stretch in BASES_ONLY.finditer(genome):
            # the k-mers of this stretch in order; a stretch shorter than k has none
            previous = None
            for kmer in windows(stretch.group(), k, both_strands):
                if kmer not in colors:
                    colors[kmer] = set()
                    edges[kmer] = set()  # every node gets an entry, even with no edge
                colors[kmer].add(genome_id)
                # two k-mers in a row are the two ends of a (k+1)-mer of the genome
                if previous is not None:
                    edges[previous].add(kmer)
                    if both_strands:
                        edges[kmer].add(previous)  # the same edge read from the other strand
                previous = kmer

    return Graph(colors, edges, k, len(genomes), both_strands)


# Sorted list of the genomes that contain the k-mer; [] if it is not a node.
def genomes_with(graph, kmer):
    key = canonical(kmer) if graph.both_strands else kmer
    return sorted(graph.colors.get(key, ()))


# Sorted list of the k-mers joined to this one by an edge; [] if it is not a node.
def neighbors(graph, kmer):
    key = canonical(kmer) if graph.both_strands else kmer
    return sorted(graph.edges.get(key, ()))


# Returns (votes, found), both int64: votes[i, g] = k-mers of read i that
# genome g contains; found[i] = k-mers of read i that are in the graph.
def votes(graph, reads):
    counts = np.zeros((len(reads), graph.num_genomes), dtype=np.int64)
    found = np.zeros(len(reads), dtype=np.int64)
    for i, read in enumerate(reads):
        for kmer in windows(read, graph.k, graph.both_strands):
            members = graph.colors.get(kmer)
            if members is not None:
                found[i] += 1
                for g in members:
                    counts[i, g] += 1
    return counts, found


# For each read, the sorted list of genomes that tie for the most votes; [] if no k-mer is in the graph.
def assign(graph, reads):
    return top_voted(votes(graph, reads)[0])


# {sorted tuple of genomes: number of k-mers with exactly that color set}.
def color_patterns(graph):
    patterns = {}
    for members in graph.colors.values():
        key = tuple(sorted(members))
        patterns[key] = patterns.get(key, 0) + 1
    return patterns


# Int64 matrix S: S[a, b] = distinct k-mers in both genomes a and b; S[a, a] = those of genome a.
def shared_kmers(graph):
    d = graph.num_genomes
    shared = np.zeros((d, d), dtype=np.int64)
    for members, count in color_patterns(graph).items():
        index = np.array(members)
        shared[np.ix_(index, index)] += count
    return shared


# From the matrix of shared_kmers: U[a, b] = distinct k-mers in genome a or b; U[a, a] = those of genome a.
def union_kmers(shared):
    own = np.diag(shared)
    union = own[:, None] + own[None, :] - shared
    np.fill_diagonal(union, own)
    return union


# 1 - shared k-mers / union of k-mers (one minus the Jaccard index) for every pair of genomes.
def distances(graph):
    shared = shared_kmers(graph)
    return 1 - shared / np.maximum(union_kmers(shared), 1)
