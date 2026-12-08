"""Suffix sorting by direct comparison, in parallel.

The most direct construction: put the suffixes in order by comparing them
character by character.

1. Group the suffixes by their first PREFIX (8) characters with one counting
   sort. Every group is a contiguous block of the suffix array, and the
   groups are already in order.
2. Sort each group with quicksort, comparing two suffixes by reading the text
   from both until they differ. Groups do not depend on each other, so they
   are sorted on all cores at once.

Memory is small and predictable: the text, the suffix array, and one key per
suffix. Nothing is recursive.

The cost is in the comparisons. Comparing two suffixes takes as many steps as
they have characters in common. In unrelated genomes that is a dozen or so.
In a pangenome the suffixes that land next to each other come from the same
place in different genomes and agree for hundreds or thousands of characters,
until the next difference between those two genomes; and between two
identical copies they agree to the end of the genome. So the more similar the
collection, which is exactly what makes a pangenome index small, the slower
this gets.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ..text import LIMIT, bwt_from_suffix_array, collection_text, encode

PREFIX = 8     # characters used to split the suffixes into groups
SMALL = 16     # groups up to this size are finished by insertion sort


@njit(cache=True)
def _group(sym, prefix):
    """Counting sort of all suffixes by their first `prefix` characters.

    Returns (sa, bounds): group g is sa[bounds[g]:bounds[g + 1]]. A key reads
    the characters as digits in base 5 and stops at a terminator, so suffixes
    whose first characters include a terminator share a group whichever
    terminator it is; the comparison sort tells them apart.
    """
    n = len(sym)
    top = 5 ** (prefix - 1)
    key = np.empty(n, dtype=np.int32)
    following = 0
    for i in range(n - 1, -1, -1):
        following = sym[i] * top + following // 5 if sym[i] != 0 else 0
        key[i] = following
    bounds = np.zeros(5 * top + 1, dtype=np.int64)
    for i in range(n):
        bounds[key[i] + 1] += 1
    for g in range(1, len(bounds)):
        bounds[g] += bounds[g - 1]
    cursor = bounds[:-1].copy()
    sa = np.empty(n, dtype=np.int32)
    for i in range(n):
        sa[cursor[key[i]]] = i
        cursor[key[i]] += 1
    return sa, bounds


@njit(cache=True)
def _less(text, a, b):
    """Whether suffix a sorts before suffix b (a != b). Every terminator is a
    different character, so the two always differ before either text ends."""
    while text[a] == text[b]:
        a += 1
        b += 1
    return text[a] < text[b]


@njit(cache=True)
def _sort_range(text, sa, lo, hi):
    """Sort sa[lo:hi] by suffix order: quicksort, insertion sort for small pieces."""
    stack = np.empty(128, dtype=np.int64)
    stack[0] = lo
    stack[1] = hi - 1
    top = 2
    while top > 0:
        top -= 2
        left = stack[top]
        right = stack[top + 1]
        while right - left >= SMALL:
            pivot = sa[(left + right) // 2]
            i = left
            j = right
            while i <= j:
                while sa[i] != pivot and _less(text, sa[i], pivot):
                    i += 1
                while sa[j] != pivot and _less(text, pivot, sa[j]):
                    j -= 1
                if i <= j:
                    sa[i], sa[j] = sa[j], sa[i]
                    i += 1
                    j -= 1
            # leave the larger side for later, carry on with the smaller one
            if j - left < right - i:
                stack[top] = i
                stack[top + 1] = right
                right = j
            else:
                stack[top] = left
                stack[top + 1] = j
                left = i
            top += 2
        for x in range(left + 1, right + 1):
            value = sa[x]
            y = x - 1
            while y >= left and _less(text, value, sa[y]):
                sa[y + 1] = sa[y]
                y -= 1
            sa[y + 1] = value


@njit(cache=True, parallel=True)
def _sort_groups(text, sa, bounds):
    for g in prange(len(bounds) - 1):
        if bounds[g + 1] - bounds[g] > 1:
            _sort_range(text, sa, bounds[g], bounds[g + 1])


def build_bwt_bucket_sort(genomes: list[str], both_strands: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return (bwt, doc) for the collection; same output as every builder in pangenome.bwt.construction."""
    sym, doc = encode(genomes, both_strands)
    if len(sym) > LIMIT:
        raise ValueError(f"text of {len(sym):,} characters is too long for 32-bit positions")
    sa, bounds = _group(sym, PREFIX)
    text, _alphabet = collection_text(sym, doc, False)
    _sort_groups(text, sa, bounds)
    return bwt_from_suffix_array(sym, doc, sa, both_strands)
