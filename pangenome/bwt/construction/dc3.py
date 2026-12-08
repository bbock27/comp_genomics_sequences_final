"""DC3, the skew algorithm (Kärkkäinen and Sanders 2003).

The other linear-time way to build a suffix array, older than SA-IS and built
on a different idea: sort two thirds of the suffixes recursively, then get
the last third almost for free.

1. Take the suffixes that start at positions i with i mod 3 = 1 or 2. Sort
   them by their first three characters (three passes of radix sort) and
   number the distinct triples in order. If some triples are equal, the
   numbers form a text two thirds as long whose suffix order is the order
   wanted: solve it recursively.
2. A suffix at a position with i mod 3 = 0 is its first character followed by
   a suffix from step 1, whose rank is now known. One more radix pass sorts
   them.
3. Merge the two sorted lists. Any two suffixes can be compared by looking at
   one or two characters and then at ranks from step 1.

No comparison ever reads more than three characters, so, like SA-IS, the
similarity of the genomes does not matter. The price is the working arrays:
every level keeps its text, two arrays for the two-thirds sample, and two for
the remaining third, all at 4 bytes, and the next level is two thirds the
size rather than SA-IS's half or less.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from ..text import LIMIT, bwt_from_suffix_array, collection_text, encode


@njit(cache=True)
def _radix_pass(source, target, keys, offset, n, alphabet):
    """Stable sort of source[:n] into target by keys[source[i] + offset], keys in 0..alphabet."""
    count = np.zeros(alphabet + 1, dtype=np.int64)
    for i in range(n):
        count[keys[source[i] + offset]] += 1
    total = 0
    for c in range(alphabet + 1):
        here = count[c]
        count[c] = total
        total += here
    for i in range(n):
        c = keys[source[i] + offset]
        target[count[c]] = source[i]
        count[c] += 1


@njit(cache=True)
def _sample_position(sa12, t, n0):
    """Text position of the sampled suffix at rank t."""
    return sa12[t] * 3 + 1 if sa12[t] < n0 else (sa12[t] - n0) * 3 + 2


@njit(cache=True)
def _dc3(s, sa, n, alphabet):
    """Fill sa[:n] with the suffix array of s[:n]. s holds 1..alphabet and is
    followed by three zeros."""
    n0 = (n + 2) // 3
    n1 = (n + 1) // 3
    n2 = n // 3
    n02 = n0 + n2
    s12 = np.zeros(n02 + 3, dtype=np.int32)
    sa12 = np.zeros(n02 + 3, dtype=np.int32)

    # 1. the suffixes at positions 1 and 2 mod 3, by their first three characters
    j = 0
    for i in range(n + (n0 - n1)):
        if i % 3 != 0:
            s12[j] = i
            j += 1
    _radix_pass(s12, sa12, s, 2, n02, alphabet)
    _radix_pass(sa12, s12, s, 1, n02, alphabet)
    _radix_pass(s12, sa12, s, 0, n02, alphabet)
    names = 0
    c0 = -1
    c1 = -1
    c2 = -1
    for i in range(n02):
        p = sa12[i]
        if s[p] != c0 or s[p + 1] != c1 or s[p + 2] != c2:
            names += 1
            c0 = s[p]
            c1 = s[p + 1]
            c2 = s[p + 2]
        if p % 3 == 1:
            s12[p // 3] = names
        else:
            s12[p // 3 + n0] = names
    if names < n02:  # some triples are equal: sort the text of names
        _dc3(s12, sa12, n02, names)
        for i in range(n02):
            s12[sa12[i]] = i + 1
    else:
        for i in range(n02):
            sa12[s12[i] - 1] = i

    # 2. the suffixes at positions 0 mod 3, by first character and the rank of what follows
    s0 = np.empty(n0, dtype=np.int32)
    sa0 = np.empty(n0, dtype=np.int32)
    j = 0
    for i in range(n02):
        if sa12[i] < n0:
            s0[j] = 3 * sa12[i]
            j += 1
    _radix_pass(s0, sa0, s, 0, n0, alphabet)

    # 3. merge
    p = 0
    t = n0 - n1
    k = 0
    while k < n:
        i = _sample_position(sa12, t, n0)
        j = sa0[p]
        if sa12[t] < n0:
            a = s12[sa12[t] + n0]
            b = s12[j // 3]
            sample_first = s[i] < s[j] or (s[i] == s[j] and a <= b)
        else:
            a = s12[sa12[t] - n0 + 1]
            b = s12[j // 3 + n0]
            sample_first = (s[i] < s[j] or (s[i] == s[j] and (
                s[i + 1] < s[j + 1] or (s[i + 1] == s[j + 1] and a <= b))))
        if sample_first:
            sa[k] = i
            k += 1
            t += 1
            if t == n02:  # only suffixes of the last third are left
                while p < n0:
                    sa[k] = sa0[p]
                    p += 1
                    k += 1
        else:
            sa[k] = j
            k += 1
            p += 1
            if p == n0:  # only sampled suffixes are left
                while t < n02:
                    sa[k] = _sample_position(sa12, t, n0)
                    t += 1
                    k += 1


def suffix_array_dc3(sym: np.ndarray, doc: np.ndarray) -> np.ndarray:
    """Suffix array of the collection text (see pangenome.bwt.text.encode), as int32."""
    n = len(sym)
    if n + 3 > LIMIT:
        raise ValueError(f"text of {n:,} characters is too long for 32-bit positions")
    text, alphabet = collection_text(sym, doc, False)  # 1 .. alphabet - 1, every terminator different
    s = np.zeros(n + 3, dtype=np.int32)
    s[:n] = text
    del text
    sa = np.empty(n, dtype=np.int32)
    if n == 1:
        sa[0] = 0
    else:
        _dc3(s, sa, n, np.int64(alphabet - 1))
    return sa


def build_bwt_dc3(genomes: list[str], both_strands: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return (bwt, doc) for the collection; same output as every builder in pangenome.bwt.construction."""
    sym, doc = encode(genomes, both_strands)
    return bwt_from_suffix_array(sym, doc, suffix_array_dc3(sym, doc), both_strands)
