"""Ways to construct the collection BWT, side by side.

Every builder here takes (genomes, both_strands) and returns the same
(bwt, doc), described in pangenome.bwt.text. They differ in how they get
there, and so in time, memory, and what kind of collection they cope with.

    name             module                              idea
    prefix_doubling  .prefix_doubling                    sort suffixes by their first 1, 2, 4, 8, ... characters
    sais             .sais                               induced sorting (SA-IS), 64-bit arrays
    sais32           .sais32                             SA-IS, 32-bit arrays
    sais_compact     .sais_compact                       SA-IS, 1-byte text, names kept inside the suffix array
    bucket_sort      .bucket_sort                        split suffixes by their first 8 bases, sort each bucket by
                                                         direct comparison, buckets in parallel
    merge            .merge                              one small BWT per genome, merged pairwise (Holt and McMillan)
    pfp              .pfp                                prefix-free parsing: sort a dictionary of phrases and the
                                                         parse, never the suffixes of the text (Boucher et al.)
    dc3              .dc3                                the skew algorithm: sort two thirds of the suffixes
                                                         recursively, derive the rest (Kärkkäinen and Sanders)
    insertion        .insertion                          grow the BWT one character at a time in a structure that
                                                         allows inserts (the ropebwt and BCR family)

Compare them:

    python -m experiments.bwt_construction run [--full]
"""

from __future__ import annotations

from .bucket_sort import build_bwt_bucket_sort
from .dc3 import build_bwt_dc3
from .insertion import build_bwt_insertion
from .merge import build_bwt_merge
from .pfp import build_bwt_pfp
from .prefix_doubling import build_bwt
from .sais import build_bwt_sais
from .sais32 import build_bwt_sais32
from .sais_compact import build_bwt_sais_compact

BUILDERS = {
    "prefix_doubling": build_bwt,
    "sais": build_bwt_sais,
    "sais32": build_bwt_sais32,
    "sais_compact": build_bwt_sais_compact,
    "bucket_sort": build_bwt_bucket_sort,
    "merge": build_bwt_merge,
    "pfp": build_bwt_pfp,
    "dc3": build_bwt_dc3,
    "insertion": build_bwt_insertion,
}


def builder(name: str):
    if name not in BUILDERS:
        raise ValueError(f"unknown builder {name!r}; choose from {', '.join(BUILDERS)}")
    return BUILDERS[name]
