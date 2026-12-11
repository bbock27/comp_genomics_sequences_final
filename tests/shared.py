"""Helpers shared by the test files."""

from pangenome.bwt.construction import bwt_prefix_doubling, construct_from_genomes
from pangenome.bwt.text import SYMBOLS


def build_bwt(genomes, both_strands=False, builder=bwt_prefix_doubling):
    """(bwt, doc) of the collection. Uses prefix doubling unless another builder is given."""
    built = construct_from_genomes(genomes, both_strands, builder)
    return built.bwt, built.doc


def bwt_string(bwt):
    return "".join(SYMBOLS[c] for c in bwt.tolist())


def mutated(rng, sequence, rate):
    """The sequence with each base redrawn at random with probability rate."""
    return "".join(c if rng.random() > rate else rng.choice("ACGT") for c in sequence)
