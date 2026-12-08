"""Backward search and read voting, written once for every step of the index.

The steps of pangenome.bwt.index store the BWT differently, so they count
differently, but they search the same way. Everything here takes the step's
counting function and its data:

    rank(store, c, i)   the number of character c in the first i rows
    store               whatever that function needs: a tuple of the step's arrays

Backward search. The rows whose suffixes start with a pattern P are one
contiguous range [lo, hi). Starting from all rows (the empty pattern), each
character c put in front of the pattern narrows the range with

    lo = C[c] + rank(c, lo)        hi = C[c] + rank(c, hi)

where C[c] (first[c] below) is the number of BWT characters smaller than c.
A pattern of length m costs 2m rank operations, whatever the size of the
collection. The pattern occurs hi - lo times, and the genomes that contain it
are the distinct values of doc[lo:hi]. No suffix array is stored and no
positions are reported.

Terminators never match: a pattern holds only A, C, G, T, and every
terminator is a different character, so a match cannot run from one sequence
into the next.

Read assignment. A read without errors is one backward search. A read with
errors has no exact match, so it is cut into the pieces that do match:

1. Search backward from the end of the read for as long as the range is not
   empty. That gives the longest suffix of the read that occurs somewhere.
2. If it is at least min_length long, every genome in its range gets as many
   votes as the piece has bases.
3. Skip the base that could not be added (for a substitution error, that is
   the wrong base) and start again from the base before it.

The read is assigned to every genome that ties for the most votes. A read
that matches end to end gives all its votes in one piece, so the result is
then exactly the set of genomes that contain it.
"""

from __future__ import annotations

import numpy as np
from numba import njit

_CODE = np.zeros(256, dtype=np.uint8)  # A, C, G, T -> 1..4 as in the BWT; anything else 0
for _i, _c in enumerate("ACGT"):
    _CODE[ord(_c)] = _i + 1


def encode_pattern(pattern: str) -> np.ndarray:
    return _CODE[np.frombuffer(pattern.encode("ascii"), dtype=np.uint8)]


@njit(cache=True)
def extend(rank, store, first, c, lo, hi):
    """The row range after putting character c in front of the pattern."""
    return first[c] + rank(store, c, lo), first[c] + rank(store, c, hi)


@njit(cache=True)
def search(rank, store, first, pattern):
    """Row range [lo, hi) of the suffixes that start with pattern; lo == hi if
    it does not occur. first[5] is the number of rows."""
    lo, hi = 0, first[5]
    for k in range(len(pattern) - 1, -1, -1):
        c = pattern[k]
        if c == 0:
            return 0, 0
        lo, hi = extend(rank, store, first, c, lo, hi)
        if lo >= hi:
            return 0, 0
    return lo, hi


@njit(cache=True)
def vote(rank, store, first, doc, pattern, min_length, votes, seen, stamp):
    """Add the votes of one read to votes[genome]; see the module docstring.

    seen[g] == stamp marks genomes already counted for the current piece.
    Returns (bases in pieces that voted, next unused stamp).
    """
    matched = 0
    end = len(pattern)  # the piece being grown is pattern[begin:end]
    while end > 0:
        lo, hi = 0, first[5]
        begin = end
        while begin > 0 and pattern[begin - 1] != 0:
            new_lo, new_hi = extend(rank, store, first, pattern[begin - 1], lo, hi)
            if new_lo >= new_hi:
                break
            lo, hi = new_lo, new_hi
            begin -= 1
        length = end - begin
        if length >= min_length:
            matched += length
            stamp += 1
            for row in range(lo, hi):
                g = doc[row]
                if seen[g] != stamp:
                    seen[g] = stamp
                    votes[g] += length
        end = begin - 1  # skip the base that could not be added
    return matched, stamp


@njit(cache=True)
def assign_all(rank, store, first, doc, codes, offsets, d, min_length):
    """Votes for every read. codes holds all reads end to end; read i is
    codes[offsets[i]:offsets[i + 1]]."""
    reads = len(offsets) - 1
    votes = np.zeros((reads, d), dtype=np.int64)
    matched = np.zeros(reads, dtype=np.int64)
    seen = np.zeros(d, dtype=np.int64)
    stamp = 0
    for i in range(reads):
        matched[i], stamp = vote(rank, store, first, doc, codes[offsets[i]:offsets[i + 1]], min_length,
                                 votes[i], seen, stamp)
    return votes, matched


class Queries:
    """The questions every step answers, in terms of its rank function and data.

    A step provides rank (a numba function rank(store, c, i)), store(), and
    the attributes first, doc, num_genomes and both_strands.
    """

    rank = None

    def store(self) -> tuple:
        raise NotImplementedError

    def search(self, pattern: str) -> tuple[int, int]:
        """Row range [lo, hi) of the pattern; hi - lo is its number of occurrences."""
        lo, hi = search(self.rank, self.store(), self.first, encode_pattern(pattern))
        return int(lo), int(hi)

    def count(self, pattern: str) -> int:
        lo, hi = self.search(pattern)
        return hi - lo

    def genomes_with(self, pattern: str) -> list[int]:
        """Genomes that contain the pattern (on either strand when both are indexed)."""
        lo, hi = self.search(pattern)
        return np.unique(self.doc[lo:hi]).tolist()

    def votes(self, reads: list[str], min_length: int = 20) -> tuple[np.ndarray, np.ndarray]:
        """(votes, matched): votes[i, g] = bases of read i in matching pieces
        that occur in genome g; matched[i] = bases of read i in such pieces."""
        if not reads:
            return np.zeros((0, self.num_genomes), dtype=np.int64), np.zeros(0, dtype=np.int64)
        codes = encode_pattern("".join(reads))
        offsets = np.zeros(len(reads) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(r) for r in reads])
        return assign_all(self.rank, self.store(), self.first, self.doc, codes, offsets, self.num_genomes,
                          min_length)

    def assign(self, reads: list[str], min_length: int = 20) -> list[list[int]]:
        """For each read, the genomes that tie for the most votes ([] if no
        piece of the read matched)."""
        votes, _ = self.votes(reads, min_length)
        best = votes.max(axis=1, initial=0)
        return [np.nonzero(row == top)[0].tolist() if top > 0 else [] for row, top in zip(votes, best)]
