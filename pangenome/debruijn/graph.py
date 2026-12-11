"""Colored de Bruijn graph of a collection of genomes.

Slide a window of length k along every genome. Each distinct window (a k-mer)
is a node, and its color is the set of genomes it was seen in, numbered by
their position in the input list (0 for the first genome).

Slide a window of length k+1 the same way. Each one is an edge from its first
k bases to its last k bases. Two k-mers are joined only if they sit next to
each other in some genome. Overlapping in k-1 bases is not enough. With k = 2
and the genomes "AAC" and "CG", the nodes AC and CG overlap in C, but ACG is
in no genome, so there is no edge from AC to CG.

Both strands. A genome can be read from either strand, so a k-mer and its
reverse complement are the same piece of DNA. With both_strands=True (the
default) the graph is the one above built from every genome and its reverse
complement, with each k-mer and its reverse complement merged into one node.
The node is named by its canonical form, whichever of the two comes first
alphabetically:

    canonical("ACG") == "ACG"      its reverse complement is "CGT"
    canonical("CGT") == "ACG"

A read is then found no matter which strand it was sequenced from, like with
the BWT of both strands. Merging the two strands also merges the two
directions of an edge: reading the other strand turns the edge x -> y into
rc(y) -> rc(x), and both join the same two nodes. So with both strands
edges[x] is the set of nodes next to x on either side, and y in edges[x]
means x in edges[y]. With both_strands=False only the forward strands are
read and edges[x] is the set of k-mers that follow x.

A window that holds a character other than A, C, G, T is skipped, so no node
or edge crosses an N.

Example:

    colors, edges = build_graph(["ACGT", "ACGA"], 3, both_strands=False)

    colors == {"ACG": {0, 1}, "CGT": {0}, "CGA": {1}}
    edges  == {"ACG": {"CGT", "CGA"}, "CGT": set(), "CGA": set()}

Both dictionaries have the same keys, the nodes. DebruijnGraph holds the two
and answers our questions:

    graph.genomes_with(kmer)   the genomes that contain a k-mer
    graph.neighbors(kmer)      the k-mers joined to it by an edge
    graph.patterns()           how many k-mers carry each distinct set of genomes
    graph.votes(reads)         for every read, how many of its k-mers each genome contains
"""

import re

import numpy as np

from pangenome.data.seq import revcomp

from .similarity import color_patterns

BASES_ONLY = re.compile("[ACGT]+")  # a stretch of the sequence without N or other characters


def canonical(kmer):
    return min(kmer, revcomp(kmer))


def windows(sequence, k, both_strands):
    """Every k-mer of a sequence, in canonical form when both strands count.
    A window that holds anything but A, C, G, T is skipped."""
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


def build_graph(genomes, k, both_strands=True):
    """Return (colors, edges). colors[kmer] is the set of genomes that contain
    the k-mer; edges[kmer] is the set of k-mers it has an edge to."""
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

    return colors, edges


class DebruijnGraph:
    def __init__(self, colors, edges, k, num_genomes, both_strands):
        self.colors = colors
        self.edges = edges
        self.k = k
        self.num_genomes = num_genomes
        self.both_strands = both_strands

    @classmethod
    def build(cls, genomes, k, both_strands=True):
        colors, edges = build_graph(genomes, k, both_strands)
        return cls(colors, edges, k, len(genomes), both_strands)

    def __len__(self):
        return len(self.colors)

    def genomes_with(self, kmer):
        key = canonical(kmer) if self.both_strands else kmer
        return sorted(self.colors.get(key, ()))

    def neighbors(self, kmer):
        """The k-mers joined to this one by an edge: the ones that follow it
        with one strand, the ones on either side with both."""
        key = canonical(kmer) if self.both_strands else kmer
        return sorted(self.edges.get(key, ()))

    def patterns(self):
        """{genomes: number of k-mers in exactly those genomes}, genomes a sorted tuple."""
        return color_patterns(self.colors)

    def votes(self, reads):
        """Returns (votes, found). votes[i, g] is the number of k-mers of read i
        that genome g contains, found[i] the number that are in the graph at all."""
        votes = np.zeros((len(reads), self.num_genomes), dtype=np.int64)
        found = np.zeros(len(reads), dtype=np.int64)
        for i, read in enumerate(reads):
            for kmer in windows(read, self.k, self.both_strands):
                members = self.colors.get(kmer)
                if members is not None:
                    found[i] += 1
                    for g in members:
                        votes[i, g] += 1
        return votes, found
