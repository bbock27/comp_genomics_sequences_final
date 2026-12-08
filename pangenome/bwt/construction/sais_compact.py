"""SA-IS with less memory: a 1-byte text and no separate table of names.

pangenome.bwt.construction.sais32 keeps three arrays of 4 bytes per character at the
top level of SA-IS: the text, the suffix array, and the table that gives each
LMS substring its number. Two of them do not need to be that big.

The text. Its alphabet is four bases, one terminator per sequence, and a
final sentinel. Up to 251 sequences that fits one byte per character.

The names. After the LMS substrings are sorted, only the LMS positions in the
suffix array matter, and there are at most half as many of them as there are
characters. So the sorted LMS positions are moved to the front of the suffix
array, and the rest of the array is free. Two LMS positions are never next to
each other, so position p can keep its name in free slot p // 2 without two
positions colliding. Reading the free part from left to right then gives the
names in text order, which is the shorter text for the next level.

Only the top level is changed. The shorter text is solved by the 32-bit SA-IS
of pangenome.bwt.construction.sais32: it is at most half as long, so its arrays
matter less.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from ..text import LIMIT, bwt_from_suffix_array, collection_text, encode
from .sais32 import sais_int32
from .sais_core import bucket_tails, induce, same_lms_substring


@njit(cache=True)
def sais_narrow_text(text, alphabet, sa):
    """Fill sa (int32) with the suffix array of text; text ends with a unique 0."""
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
    m = 0  # number of LMS positions
    for i in range(1, n):
        if s_type[i] and not s_type[i - 1]:
            c = text[i]
            sa[pointer[c]] = i
            pointer[c] -= 1
            m += 1
    induce(text, s_type, counts, pointer, sa)

    # 3. sorted LMS positions to the front; names in the free part, at m + position // 2
    k = 0
    for i in range(n):
        p = sa[i]
        if p > 0 and s_type[p] and not s_type[p - 1]:
            sa[k] = p
            k += 1
    for i in range(m, n):
        sa[i] = -1
    names = 0
    previous = -1
    for i in range(m):
        p = sa[i]
        if previous >= 0 and not same_lms_substring(text, s_type, previous, p):
            names += 1
        sa[m + p // 2] = names
        previous = p
    names += 1
    reduced = np.empty(m, dtype=np.int32)
    j = 0
    for i in range(m, n):
        if sa[i] >= 0:
            reduced[j] = sa[i]
            j += 1
    lms_position = np.empty(m, dtype=np.int32)
    j = 0
    for i in range(1, n):
        if s_type[i] and not s_type[i - 1]:
            lms_position[j] = i
            j += 1

    reduced_sa = np.empty(m, dtype=np.int32)
    if names == m:  # every substring is distinct, so the order is already known
        for i in range(m):
            reduced_sa[reduced[i]] = i
    else:
        sais_int32(reduced, names, reduced_sa)
    reduced = np.empty(0, dtype=np.int32)  # free it

    # 4. LMS suffixes in their true order, then induce everything else
    sa[:] = -1
    bucket_tails(counts, pointer)
    for i in range(m - 1, -1, -1):
        p = lms_position[reduced_sa[i]]
        c = text[p]
        sa[pointer[c]] = p
        pointer[c] -= 1
    induce(text, s_type, counts, pointer, sa)


def suffix_array_compact(sym: np.ndarray, doc: np.ndarray) -> np.ndarray:
    """Suffix array of the collection text (see pangenome.bwt.text.encode), as int32."""
    if len(sym) + 1 > LIMIT:
        raise ValueError(f"text of {len(sym):,} characters is too long for 32-bit positions")
    text, alphabet = collection_text(sym, doc, True)
    sa = np.empty(len(text), dtype=np.int32)
    sais_narrow_text(text, np.int64(alphabet), sa)
    return sa[1:]  # row 0 is the sentinel's own suffix


def build_bwt_sais_compact(genomes: list[str], both_strands: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return (bwt, doc) for the collection; same output as every builder in pangenome.bwt.construction."""
    sym, doc = encode(genomes, both_strands)
    return bwt_from_suffix_array(sym, doc, suffix_array_compact(sym, doc), both_strands)
