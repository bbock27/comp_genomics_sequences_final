"""BWT and document array of a collection of genomes, built with SA-IS.

Same output as pangenome.bwt.construction.prefix_doubling, built a different
way. Prefix doubling re-sorts the whole array once per round. SA-IS (Nong,
Zhang and Chan 2011) builds the suffix array in time linear in the length of
the text, without any comparison sort.

How SA-IS works:

1. Classify every suffix as S-type (smaller than the suffix after it) or
   L-type (larger). An S-type position whose left neighbour is L-type is an
   LMS position ("leftmost S"). At most half of all positions are LMS.
2. The text is cut into LMS substrings, each running from one LMS position to
   the next. Sort them with one "induced sort": drop the LMS positions at the
   ends of their first-character buckets, then one left-to-right pass places
   the L-type suffixes and one right-to-left pass places the S-type ones.
3. Give each distinct LMS substring a number, in sorted order. Replacing every
   LMS substring by its number gives a shorter text. If the numbers are all
   different the order of the LMS suffixes is known; otherwise solve the
   shorter text recursively.
4. Put the LMS suffixes into their buckets in their true order and repeat the
   two induced-sort passes. This time the result is the full suffix array.

The collection text follows pangenome.bwt.text: every genome has its own
terminator, and terminators sort before all bases in genome order. SA-IS also
needs a final character smaller than everything else, so one extra sentinel is
appended and its row is dropped at the end. Because every terminator is
unique, the sentinel does not change the order of any other suffix.

The text, the suffix array and the table of names are the big arrays, and
every pass jumps around in them, so narrower integers save time as well as
memory. They are 32-bit whenever the text is shorter than 2^31 characters and
64-bit otherwise.

The suffix array is only an intermediate. It is dropped once the BWT has been
read off it.
"""

import numpy as np
from numba import njit

from ..text import LIMIT, bwt_from_suffix_array
from .sais_core import bucket_tails, induce, same_lms_substring


@njit(cache=True)
def sais(text, alphabet, sa):
    """Fill sa with the suffix array of text.

    text holds integers in [0, alphabet); its last character must be 0 and
    appear nowhere else. Every working array takes the integer type of sa.
    """
    n = len(text)
    if n == 1:
        sa[0] = 0
        return

    # 1. suffix types and bucket sizes
    s_type = np.zeros(n, dtype=np.bool_)
    s_type[n - 1] = True
    for i in range(n - 2, -1, -1):
        s_type[i] = text[i] < text[i + 1] or (text[i] == text[i + 1] and s_type[i + 1])
    counts = np.zeros(alphabet, dtype=sa.dtype)
    for i in range(n):
        counts[text[i]] += 1
    pointer = np.empty(alphabet, dtype=sa.dtype)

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
    name = np.full(n, -1, dtype=sa.dtype)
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

    lms_position = np.empty(lms_count, dtype=sa.dtype)
    reduced = np.empty(lms_count, dtype=sa.dtype)
    j = 0
    for i in range(1, n):
        if name[i] >= 0:
            lms_position[j] = i
            reduced[j] = name[i]
            j += 1
    name = np.empty(0, dtype=sa.dtype)  # done with it; free it before recursing

    reduced_sa = np.empty(lms_count, dtype=sa.dtype)
    if names == lms_count:  # every substring is distinct, so the order is already known
        for i in range(lms_count):
            reduced_sa[reduced[i]] = i
    else:
        sais(reduced, names, reduced_sa)

    # 4. LMS suffixes in their true order, then induce everything else
    sa[:] = -1
    bucket_tails(counts, pointer)
    for i in range(lms_count - 1, -1, -1):
        p = lms_position[reduced_sa[i]]
        c = text[p]
        sa[pointer[c]] = p
        pointer[c] -= 1
    induce(text, s_type, counts, pointer, sa)


def suffix_array_sais(sym, doc):
    """Suffix array of the collection text (see pangenome.bwt.text.encode)."""
    n = len(sym)
    d = int(doc.max()) + 1
    width = np.int32 if n + 1 <= LIMIT else np.int64  # 32-bit if it holds every position
    # 0 = final sentinel, 1..d = terminator of sequence 0..d-1, then A, C, G, T
    text = np.empty(n + 1, dtype=width)
    text[:n] = sym
    text[:n] += d
    ends = np.flatnonzero(sym == 0)
    text[ends] = doc[ends].astype(width) + 1
    text[n] = 0
    sa = np.empty(n + 1, dtype=width)
    sais(text, np.int64(d + 5), sa)
    return sa[1:]  # row 0 is the sentinel's own suffix


def bwt_sais(text):
    """The BWT of the collection (a text.Bwt), read off the suffix array."""
    return bwt_from_suffix_array(text, suffix_array_sais(text.sym, text.sequence))
