"""Pangenome indexes and analyses (numpy + numba).

data       genomes, collections, reads and their ground truth (no index)
bwt        the BWT index: construction, search, read assignment, similarity
debruijn   the colored de Bruijn graph, answering the same two questions
scoring    turns votes into an assignment and scores the answers of either index
"""
