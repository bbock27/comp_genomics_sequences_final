"""Three ways to build the collection BWT.

Every builder is a function that takes the encoded collection text
(text.EncodedText) and returns the same BWT and document array (text.Bwt).
They differ in how they get there, so in time and memory and in which
collections they handle well.

    function             module             idea
    bwt_prefix_doubling  .prefix_doubling   sort suffixes by their first 1, 2, 4, 8, ... characters
    bwt_sais             .sais              induced sorting (SA-IS)
    bwt_insertion        .insertion         grow the BWT one character at a time in a structure that
                                            allows inserts (the ropebwt and BCR family)

bwt_prefix_doubling and bwt_sais sort the suffixes of the text and read the
BWT off the suffix array. bwt_insertion never holds a suffix array.

    from pangenome.bwt.construction import bwt_sais
    from pangenome.bwt.text import EncodedText
    result = bwt_sais(EncodedText.from_genomes(genomes))   # result.bwt, result.doc

A builder is passed around as the function itself:

    RunLengthBwtIndex.build(genomes, builder=bwt_insertion)

Compare them:

    python -m experiments.bwt_construction [--full]
"""

from ..text import EncodedText
from .insertion import bwt_insertion
from .prefix_doubling import bwt_prefix_doubling
from .sais import bwt_sais

BUILDERS = [bwt_prefix_doubling, bwt_sais, bwt_insertion]
DEFAULT_BUILDER = bwt_sais


def builder_name(builder):
    """What a builder is called in tables and on the command line: its function name without bwt_."""
    return builder.__name__.removeprefix("bwt_")


def construct_from_genomes(genomes, both_strands=True, builder=DEFAULT_BUILDER):
    """The BWT of genomes given as strings."""
    return builder(EncodedText.from_genomes(genomes, both_strands))
