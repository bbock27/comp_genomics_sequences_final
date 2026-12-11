"""The colored de Bruijn graph of a genome collection, kept in Python dictionaries.

    graph = build_graph(genomes, k=31)   # genomes: a list of strings
    assign(graph, reads)                 # for each read, the genomes it belongs to
    distances(graph)                     # 1 - shared k-mers / all k-mers, for every pair

Nodes and colors. Slide a window of length k along every genome. Each distinct
window (a k-mer) is a node, and its color is the set of genomes it was seen
in, numbered by their position in the input list (0 for the first genome).

Edges. Slide a window of length k+1 the same way. Each one is an edge from its
first k bases to its last k bases. Two k-mers are joined only if they sit next
to each other in some genome. Overlapping in k-1 bases is not enough. With
k = 2 and the genomes "AAC" and "CG", the nodes AC and CG overlap in C, but
ACG is in no genome, so there is no edge from AC to CG.

Both strands. A k-mer and its reverse complement are the same piece of DNA.
With both_strands=True (the default) the two are one node, named by its
canonical form, whichever of the two comes first alphabetically:

    canonical("ACG") == "ACG"      its reverse complement is "CGT"
    canonical("CGT") == "ACG"

A read is then found no matter which strand it was sequenced from. Merging the
strands also merges the two directions of an edge: reading the other strand
turns the edge x -> y into rc(y) -> rc(x), and both join the same two nodes.
So with both strands edges[x] is the set of nodes next to x on either side,
and y in edges[x] means x in edges[y]. With both_strands=False only the
forward strands are read and edges[x] is the set of k-mers that follow x.

A window that holds a character other than A, C, G, T is skipped, so no node
or edge crosses an N.

    graph = build_graph(["ACGT", "ACGA"], 3, both_strands=False)
    graph.colors == {"ACG": {0, 1}, "CGT": {0}, "CGA": {1}}
    graph.edges  == {"ACG": {"CGT", "CGA"}, "CGT": set(), "CGA": set()}

Read voting. Each k-mer of the read is looked up, and every genome that
contains the k-mer gets one vote. The read is assigned to every genome that
ties for the most votes. A read without errors has all its k-mers in each
genome that contains it. A wrong base breaks the k-mers that cover it (up to
k of them), and the rest still vote. Unlike the BWT search, the graph does
not check that the k-mers sit next to each other in a genome. A read shorter
than k has no k-mer and is not assigned.

Similarity. Two genomes are similar when they share most of their k-mers.
With K(A) the set of distinct k-mers of A:

    similarity = |K(A) and K(B)| / |K(A) or K(B)|        distance = 1 - similarity

(the Jaccard index: 1 for identical genomes, 0 when no k-mer is shared). One
pass over the nodes groups them by color set, so each distinct set of genomes
is handled once no matter how many k-mers have it.

The graph is simple, slow and large (about 570 bytes per k-mer), so it is
only for small collections.
"""

import re
from dataclasses import dataclass

import numpy as np

from data import revcomp, top_voted

DEFAULT_K = 31
BASES_ONLY = re.compile("[ACGT]+")  # a stretch of the sequence without N or other characters


@dataclass
class Graph:
    """The graph. Make one with build_graph. Both dictionaries have the same
    keys, the nodes.

    colors        {k-mer: set of genomes that contain it}
    edges         {k-mer: set of k-mers it has an edge to}
    k             length of a k-mer
    num_genomes   genomes in the collection
    both_strands  whether a k-mer and its reverse complement are one node
    """

    colors: dict
    edges: dict
    k: int
    num_genomes: int
    both_strands: bool


def canonical(kmer):
    """The k-mer or its reverse complement, whichever comes first alphabetically."""
    return min(kmer, revcomp(kmer))


def windows(sequence, k, both_strands):
    """Every k-mer of a sequence in order, in canonical form when both strands
    count. A window that holds anything but A, C, G, T is skipped."""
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
    """Build the colored de Bruijn graph of a list of genomes. Returns a Graph."""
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


def genomes_with(graph, kmer):
    """Sorted list of the genomes that contain the k-mer (on either strand
    when both_strands). [] if it is not a node."""
    key = canonical(kmer) if graph.both_strands else kmer
    return sorted(graph.colors.get(key, ()))


def neighbors(graph, kmer):
    """Sorted list of the k-mers joined to this one by an edge: the ones that
    follow it with one strand, the ones on either side with both."""
    key = canonical(kmer) if graph.both_strands else kmer
    return sorted(graph.edges.get(key, ()))


# ============================================================ read voting

def votes(graph, reads):
    """Votes of a list of reads (strings). Returns (votes, found), both int64:
    votes[i, g] is the number of k-mers of read i that genome g contains,
    found[i] the number that are in the graph at all."""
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


def assign(graph, reads):
    """For each read, the sorted list of genomes that tie for the most votes
    ([] if none of its k-mers is in the graph)."""
    return top_voted(votes(graph, reads)[0])


# ============================================================ similarity

def color_patterns(graph):
    """Count the k-mers that have each distinct color set. Returns
    {genomes: count}, where genomes is a sorted tuple of genome numbers."""
    patterns = {}
    for members in graph.colors.values():
        key = tuple(sorted(members))
        patterns[key] = patterns.get(key, 0) + 1
    return patterns


def shared_kmers(graph):
    """Int64 matrix S: S[a, b] = distinct k-mers in both genomes a and b;
    S[a, a] = distinct k-mers in genome a."""
    d = graph.num_genomes
    shared = np.zeros((d, d), dtype=np.int64)
    for members, count in color_patterns(graph).items():
        index = np.array(members)
        shared[np.ix_(index, index)] += count
    return shared


def union_kmers(shared):
    """From the matrix shared_kmers returns: U[a, b] = distinct k-mers in
    genome a or genome b; U[a, a] = distinct k-mers in genome a."""
    own = np.diag(shared)
    union = own[:, None] + own[None, :] - shared
    np.fill_diagonal(union, own)
    return union


def distances(graph):
    """1 - shared k-mers / union of k-mers (one minus the Jaccard index) for
    every pair of genomes: 0 for identical genomes, 1 when nothing is shared."""
    shared = shared_kmers(graph)
    return 1 - shared / np.maximum(union_kmers(shared), 1)
