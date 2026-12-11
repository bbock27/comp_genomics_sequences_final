"""Colored de Bruijn graph of a collection.

graph         the graph (DebruijnGraph): every k-mer with the genomes that
              contain it and the edges between k-mers. With both strands a
              k-mer and its reverse complement are one node.
similarity    genome against genome similarity from shared k-mers
index         DebruijnIndex, which wraps the graph for read assignment and
              distances

"""

DEFAULT_K = 31
