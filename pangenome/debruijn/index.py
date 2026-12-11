"""The colored de Bruijn graph used as a pangenome index. It wraps the graph
(graph.py) and answers our two questions with it.

Read assignment. Each k-mer of the read is looked up, and every genome that
contains the k-mer gets one vote. The read is assigned to every genome that
ties for the most votes.

A read without errors has all its k-mers in each genome that contains it, so
those genomes tie with one vote per k-mer. A wrong base breaks the k-mers
that cover it (up to k of them), and the rest still vote.

Unlike the BWT search, the graph does not check that the k-mers sit next to
each other in a genome. A genome that holds every k-mer of a read in
different places gets the same votes as one that holds the whole read. A read
shorter than k has no k-mer and is not assigned.

Genome similarity is in similarity.py.

    index = DebruijnIndex.build(genomes)
    index.assign(reads)       # for each read, the genomes it belongs to
    index.distances()         # 1 - shared k-mers / all k-mers, for every pair
"""

from ..scoring import top_voted
from . import DEFAULT_K
from .graph import DebruijnGraph
from .similarity import measures, shared_kmers


class DebruijnIndex:
    def __init__(self, table):
        self.table = table
        self.k = table.k
        self.num_genomes = table.num_genomes
        self.both_strands = table.both_strands

    @classmethod
    def build(cls, genomes, both_strands=True, k=DEFAULT_K):
        return cls(DebruijnGraph.build(genomes, k, both_strands))

    def __len__(self):
        """Distinct k-mers (the nodes of the graph)."""
        return len(self.table)

    def genomes_with(self, pattern):
        """Genomes that contain the pattern, which must be one k-mer."""
        return self.table.genomes_with(pattern)

    def votes(self, reads):
        """Returns (votes, found). votes[i, g] is the number of k-mers of read i
        that genome g contains, found[i] the number that are in the graph at all."""
        return self.table.votes(reads)

    def assign(self, reads):
        """For each read, the genomes that tie for the most votes ([] if none of its k-mers is in the graph)."""
        votes, _found = self.votes(reads)
        return top_voted(votes)

    def similarity(self):
        """Shared k-mers, union and Jaccard similarity for every pair of genomes."""
        return measures(shared_kmers(self.table.patterns(), self.num_genomes))

    def distances(self):
        return 1 - self.similarity()["similarity"]
