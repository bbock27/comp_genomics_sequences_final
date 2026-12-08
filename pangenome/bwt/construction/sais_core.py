"""The passes that every SA-IS builder here shares.

SA-IS (see pangenome.bwt.construction.sais for the algorithm) is two things:
a recursion that decides what to sort, and the induced-sort passes that do
the sorting. The passes do not care how wide the arrays are, so the 64-bit,
32-bit, and compact builders all call these.
"""

from __future__ import annotations

from numba import njit



@njit(cache=True)
def bucket_heads(counts, heads):
    """First row of each character's bucket."""
    total = 0
    for c in range(len(counts)):
        heads[c] = total
        total += counts[c]



@njit(cache=True)
def bucket_tails(counts, tails):
    """Last row of each character's bucket."""
    total = 0
    for c in range(len(counts)):
        total += counts[c]
        tails[c] = total - 1



@njit(cache=True)
def induce(text, s_type, counts, pointer, sa):
    """Given some suffixes already in sa (the rest -1), place every L-type
    suffix and then every S-type suffix.

    A suffix is placed when the suffix one position to its right is visited:
    L-type suffixes fill their buckets from the front in a left-to-right
    pass, S-type suffixes fill theirs from the back in a right-to-left pass.
    """
    n = len(text)
    bucket_heads(counts, pointer)
    for i in range(n):
        j = sa[i] - 1
        if j >= 0 and not s_type[j]:
            c = text[j]
            sa[pointer[c]] = j
            pointer[c] += 1
    bucket_tails(counts, pointer)
    for i in range(n - 1, -1, -1):
        j = sa[i] - 1
        if j >= 0 and s_type[j]:
            c = text[j]
            sa[pointer[c]] = j
            pointer[c] -= 1



@njit(cache=True)
def same_lms_substring(text, s_type, a, b):
    """Whether the LMS substrings starting at a and b are equal (same
    characters and same types, up to and including the next LMS position)."""
    n = len(text)
    if a == n - 1 or b == n - 1:  # the sentinel's substring equals no other
        return False
    i = 0
    while True:
        a_lms = s_type[a + i] and not s_type[a + i - 1]
        b_lms = s_type[b + i] and not s_type[b + i - 1]
        if i > 0 and a_lms and b_lms:
            return True
        if a_lms != b_lms or text[a + i] != text[b + i]:
            return False
        i += 1
