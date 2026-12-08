"""SA-IS in 32-bit integers.

pangenome.bwt.construction.sais keeps the text, the suffix array, and its
table of LMS-substring names as 64-bit integers: about 24 bytes per character
at the top level of the recursion, plus the same again, smaller, at each
level below. Every pass of the algorithm also jumps around these arrays, so
their size is time as well as memory.

A text shorter than 2^31 characters needs only 32-bit positions, and the
alphabet (four bases plus one terminator per sequence) fits easily. This is
the same algorithm with every array at 4 bytes per entry; the induced-sort
passes are the shared ones of pangenome.bwt.construction.sais_core. Longer
texts are refused: use the 64-bit builder for those.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from ..text import LIMIT, encode, genome_of
from .sais_core import bucket_tails, induce, same_lms_substring



@njit(cache=True)
def sais_int32(text, alphabet, sa):
    """pangenome.bwt.construction.sais._sais with 32-bit arrays; see there for the steps."""
    n = len(text)
    if n == 1:
        sa[0] = 0
        return

    # 1. suffix types and bucket sizes
    s_type = np.zeros(n, dtype=np.bool_)
    s_type[n - 1] = True
    for i in range(n - 2, -1, -1):
        s_type[i] = text[i] < text[i + 1] or (text[i] == text[i + 1] and s_type[i + 1])
    counts = np.zeros(alphabet, dtype=np.int32)
    for i in range(n):
        counts[text[i]] += 1
    pointer = np.empty(alphabet, dtype=np.int32)

    # 2. sort the LMS substrings
    sa[:] = -1
    bucket_tails(counts, pointer)
    lms_count = 0
    for i in range(1, n):
        if s_type[i] and not s_type[i - 1]:
            c = text[i]
            sa[pointer[c]] = i
            pointer[c] -= 1
            lms_count += 1
    induce(text, s_type, counts, pointer, sa)

    # 3. number the LMS substrings in sorted order; name[p] for LMS position p
    name = np.full(n, -1, dtype=np.int32)
    names = 0
    previous = -1
    for i in range(n):
        p = sa[i]
        if p > 0 and s_type[p] and not s_type[p - 1]:
            if previous >= 0 and not same_lms_substring(text, s_type, previous, p):
                names += 1
            name[p] = names
            previous = p
    names += 1

    lms_position = np.empty(lms_count, dtype=np.int32)
    reduced = np.empty(lms_count, dtype=np.int32)
    j = 0
    for i in range(1, n):
        if name[i] >= 0:
            lms_position[j] = i
            reduced[j] = name[i]
            j += 1
    name = np.empty(0, dtype=np.int32)  # no longer needed; free it before recursing

    reduced_sa = np.empty(lms_count, dtype=np.int32)
    if names == lms_count:  # every substring is distinct, so the order is already known
        for i in range(lms_count):
            reduced_sa[reduced[i]] = i
    else:
        sais_int32(reduced, names, reduced_sa)

    # 4. LMS suffixes in their true order, then induce everything else
    sa[:] = -1
    bucket_tails(counts, pointer)
    for i in range(lms_count - 1, -1, -1):
        p = lms_position[reduced_sa[i]]
        c = text[p]
        sa[pointer[c]] = p
        pointer[c] -= 1
    induce(text, s_type, counts, pointer, sa)



def suffix_array_sais32(sym: np.ndarray, doc: np.ndarray) -> np.ndarray:
    """Suffix array of the collection text (see pangenome.bwt.text.encode), as int32."""
    n = len(sym)
    if n + 1 > LIMIT:
        raise ValueError(f"text of {n:,} characters is too long for 32-bit positions")
    d = int(doc.max()) + 1
    # 0 = final sentinel, 1..d = terminator of sequence 0..d-1, then A, C, G, T
    text = np.empty(n + 1, dtype=np.int32)
    text[:n] = sym
    text[:n] += d
    ends = np.flatnonzero(sym == 0)
    text[ends] = doc[ends].astype(np.int32) + 1
    text[n] = 0
    sa = np.empty(n + 1, dtype=np.int32)
    sais_int32(text, np.int64(d + 5), sa)
    return sa[1:]  # row 0 is the sentinel's own suffix



def build_bwt_sais32(genomes: list[str], both_strands: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return (bwt, doc) for the collection; same output as every builder in pangenome.bwt.construction."""
    sym, doc = encode(genomes, both_strands)
    sa = suffix_array_sais32(sym, doc)
    bwt_doc = genome_of(doc[sa], both_strands)
    sa -= 1  # in place; the row whose suffix starts the text wraps to the last terminator
    return sym[sa], bwt_doc
