"""The same color table in three arrays (step "packed").

The dictionary of pangenome.colored_debruijn.canonical spends most of its
memory on Python objects: a string for every k-mer and a set for every color.
Here the same information is three numpy arrays:

kmers        every distinct k-mer as one 64-bit number, sorted. A base takes
             two bits (A 00, C 01, G 10, T 11), so a k-mer of up to 32 bases
             fits, and numbers sort in the same order as the strings.
color_ids    for each k-mer, the number of its color
color_sets   one row per distinct color: color_sets[c, g] is True when
             genome g is in color c

Near-identical genomes have few distinct colors (most k-mers are in every
genome), so a k-mer costs 8 bytes for itself and 4 for its color, whatever the
number of genomes.

Looking a k-mer up is a binary search in kmers. The reverse complement of a
packed k-mer is computed from the number itself, so canonical form needs no
strings. A window with a character other than A, C, G, T is skipped.

Building: pack and sort the k-mers of each genome, merge the genomes into one
list of (k-mer, genome) pairs sorted by k-mer, and read off each k-mer's
genomes from its stretch of that list.

Same questions and same answers as the dictionary version.
"""

from __future__ import annotations

import numpy as np
from numba import njit

MAX_K = 32
_CODE = np.full(256, 4, dtype=np.uint8)  # A, C, G, T -> 0..3; anything else 4
for _i, _c in enumerate("ACGT"):
    _CODE[ord(_c)] = _i


def encode(sequence: str) -> np.ndarray:
    return _CODE[np.frombuffer(sequence.encode("ascii", "replace"), dtype=np.uint8)]


@njit(cache=True)
def pack_kmers(codes, k, both_strands, out):
    """Write the packed k-mer of every window of codes to out, in order, in
    canonical form when both strands count. Returns how many were written."""
    two, three = np.uint64(2), np.uint64(3)
    high = np.uint64(2 * (k - 1))  # where the first base of a k-mer sits
    mask = ~np.uint64(0) if k == 32 else (np.uint64(1) << np.uint64(2 * k)) - np.uint64(1)
    forward = np.uint64(0)
    reverse = np.uint64(0)  # the reverse complement of the same window
    valid = 0  # bases since the last character that is not A, C, G, T
    count = 0
    for code in codes:
        if code > 3:
            valid = 0
            continue
        base = np.uint64(code)
        forward = ((forward << two) | base) & mask
        reverse = (reverse >> two) | ((three - base) << high)
        valid += 1
        if valid >= k:
            out[count] = min(forward, reverse) if both_strands else forward
            count += 1
    return count


@njit(cache=True)
def _group(kmers, owners, words):
    """kmers is sorted, owners[i] the genome of entry i. Returns the distinct
    k-mers and, for each, its genomes as a bit mask of 64-bit words."""
    distinct = 0
    for i in range(len(kmers)):
        if i == 0 or kmers[i] != kmers[i - 1]:
            distinct += 1
    unique = np.empty(distinct, dtype=np.uint64)
    masks = np.zeros((distinct, words), dtype=np.uint64)
    at = -1
    for i in range(len(kmers)):
        if i == 0 or kmers[i] != kmers[i - 1]:
            at += 1
            unique[at] = kmers[i]
        masks[at, owners[i] // 64] |= np.uint64(1) << np.uint64(owners[i] % 64)
    return unique, masks


@njit(cache=True)
def _find(kmers, value):
    """Index of value in the sorted array kmers, or -1."""
    lo, hi = 0, len(kmers)
    while lo < hi:
        mid = (lo + hi) // 2
        if kmers[mid] < value:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < len(kmers) and kmers[lo] == value else -1


@njit(cache=True)
def _vote_all(kmers, color_ids, color_sets, codes, offsets, k, both_strands):
    """Votes for every read. codes holds all reads end to end; read i is
    codes[offsets[i]:offsets[i + 1]]."""
    reads = len(offsets) - 1
    d = color_sets.shape[1]
    votes = np.zeros((reads, d), dtype=np.int64)
    found = np.zeros(reads, dtype=np.int64)
    longest = 0
    for i in range(reads):
        longest = max(longest, offsets[i + 1] - offsets[i])
    packed = np.empty(longest, dtype=np.uint64)
    for i in range(reads):
        count = pack_kmers(codes[offsets[i]:offsets[i + 1]], k, both_strands, packed)
        for j in range(count):
            at = _find(kmers, packed[j])
            if at >= 0:
                found[i] += 1
                members = color_sets[color_ids[at]]
                for g in range(d):
                    if members[g]:
                        votes[i, g] += 1
    return votes, found


def _pack(sequence: str, k: int, both_strands: bool) -> np.ndarray:
    """The packed k-mers of a sequence, in the order of their windows."""
    codes = encode(sequence)
    out = np.empty(max(len(codes) - k + 1, 0), dtype=np.uint64)
    return out[:pack_kmers(codes, k, both_strands, out)]


def _distinct_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the distinct rows, for every row the number of its distinct row)."""
    order = np.lexsort(rows.T[::-1])
    ordered = rows[order]
    new = np.ones(len(rows), dtype=bool)
    new[1:] = (ordered[1:] != ordered[:-1]).any(axis=1)
    number = np.empty(len(rows), dtype=np.uint32)
    number[order] = np.cumsum(new) - 1
    return ordered[new], number


class PackedColorTable:
    def __init__(self, kmers: np.ndarray, color_ids: np.ndarray, color_sets: np.ndarray, k: int, both_strands: bool):
        self.kmers = kmers
        self.color_ids = color_ids
        self.color_sets = color_sets
        self.k = k
        self.num_genomes = color_sets.shape[1]
        self.both_strands = both_strands
        self.edges = None

    @classmethod
    def build(cls, genomes: list[str], k: int, both_strands: bool = True) -> "PackedColorTable":
        if not 1 <= k <= MAX_K:
            raise ValueError(f"k must be between 1 and {MAX_K} to fit a k-mer in 64 bits")
        d = len(genomes)
        # each genome's k-mers are sorted first: the stable sort below then only has to merge d sorted runs
        per_genome = [np.sort(_pack(genome, k, both_strands)) for genome in genomes]
        owners = np.repeat(np.arange(d, dtype=np.int32), [len(kmers) for kmers in per_genome])
        everything = np.concatenate(per_genome) if per_genome else np.zeros(0, dtype=np.uint64)
        del per_genome
        order = np.argsort(everything, kind="stable")
        kmers, masks = _group(everything[order], owners[order], (d + 63) // 64)
        distinct, color_ids = _distinct_rows(masks)
        genome = np.arange(d)
        color_sets = (distinct[:, genome // 64] >> (genome % 64).astype(np.uint64)) & np.uint64(1) == 1
        return cls(kmers, color_ids, color_sets, k, both_strands)

    def __len__(self) -> int:
        return len(self.kmers)

    @property
    def num_edges(self) -> None:
        return None

    @property
    def nbytes(self) -> int:
        return self.kmers.nbytes + self.color_ids.nbytes + self.color_sets.nbytes

    def genomes_with(self, kmer: str) -> list[int]:
        packed = _pack(kmer, self.k, self.both_strands) if len(kmer) == self.k else []
        at = _find(self.kmers, packed[0]) if len(packed) else -1
        return np.nonzero(self.color_sets[self.color_ids[at]])[0].tolist() if at >= 0 else []

    def patterns(self) -> dict:
        """{genomes: number of k-mers in exactly those genomes}, genomes a sorted tuple."""
        counts = np.bincount(self.color_ids, minlength=len(self.color_sets))
        return {tuple(np.nonzero(members)[0].tolist()): int(count)
                for members, count in zip(self.color_sets, counts) if count}

    def votes(self, reads: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """(votes, found): votes[i, g] = k-mers of read i that genome g
        contains; found[i] = k-mers of read i that are in the table at all."""
        if not reads:
            return np.zeros((0, self.num_genomes), dtype=np.int64), np.zeros(0, dtype=np.int64)
        codes = encode("".join(reads))
        offsets = np.zeros(len(reads) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(r) for r in reads])
        return _vote_all(self.kmers, self.color_ids, self.color_sets, codes, offsets, self.k, self.both_strands)
