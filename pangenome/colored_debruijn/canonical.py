"""The colors of a colored de Bruijn graph, with both strands (step "dict").

A genome can be read from either strand, so a k-mer and its reverse complement
are the same piece of DNA. Each is stored once, in canonical form: whichever
of the two comes first alphabetically. A read is then found whichever strand
it was sequenced from, as with the BWT of both strands.

    canonical("ACG") == "ACG"      its reverse complement is "CGT"
    canonical("CGT") == "ACG"

The table is a dictionary from each (canonical) k-mer to the set of genomes
that contain it: the colors of pangenome.colored_debruijn.graph. With
both_strands=False the k-mers are kept as read and the table is exactly that
graph, edges included. With both strands the edges are not built; neither
question below needs them.

Questions:
    table.genomes_with(kmer)   the genomes that contain a k-mer
    table.patterns()           how many k-mers carry each distinct set of genomes
    table.votes(reads)         for every read, how many of its k-mers each genome contains
"""

from __future__ import annotations

import numpy as np

from sequences.seq import revcomp

from .graph import build_graph


def canonical(kmer: str) -> str:
    return min(kmer, revcomp(kmer))


def windows(sequence: str, k: int, both_strands: bool):
    """Every k-mer of a sequence, in canonical form when both strands count."""
    last = len(sequence) - k
    if not both_strands:
        for start in range(last + 1):
            yield sequence[start : start + k]
        return
    reverse = revcomp(sequence)  # the reverse complement of sequence[s : s + k] is reverse[last - s : last - s + k]
    for start in range(last + 1):
        yield min(sequence[start : start + k], reverse[last - start : last - start + k])


class ColorTable:
    def __init__(self, colors: dict, k: int, num_genomes: int, both_strands: bool, edges: dict | None = None):
        self.colors = colors
        self.k = k
        self.num_genomes = num_genomes
        self.both_strands = both_strands
        self.edges = edges  # only for the forward-strand graph

    @classmethod
    def build(cls, genomes: list[str], k: int, both_strands: bool = True) -> "ColorTable":
        if not both_strands:
            colors, edges = build_graph(genomes, k)
            return cls(colors, k, len(genomes), False, edges)
        if k < 1:
            raise ValueError("k must be at least 1")
        colors = {}
        for genome_id, genome in enumerate(genomes):
            for kmer in windows(genome, k, True):
                if kmer not in colors:
                    colors[kmer] = set()
                colors[kmer].add(genome_id)
        return cls(colors, k, len(genomes), True)

    def __len__(self) -> int:
        return len(self.colors)

    @property
    def num_edges(self) -> int | None:
        return None if self.edges is None else sum(len(targets) for targets in self.edges.values())

    def genomes_with(self, kmer: str) -> list[int]:
        key = canonical(kmer) if self.both_strands else kmer
        return sorted(self.colors.get(key, ()))

    def patterns(self) -> dict:
        """{genomes: number of k-mers in exactly those genomes}, genomes a sorted tuple."""
        patterns = {}
        for members in self.colors.values():
            key = tuple(sorted(members))
            patterns[key] = patterns.get(key, 0) + 1
        return patterns

    def votes(self, reads: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """(votes, found): votes[i, g] = k-mers of read i that genome g
        contains; found[i] = k-mers of read i that are in the table at all."""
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
