"""BWT index of a genome collection. The report's Methods section describes the
index, read voting and the run-count distance; this header covers the details
that are only in the code.

    index = build_index(genomes)       # genomes: a list of ACGT strings
    assign(index, reads)               # for each read, the genomes it belongs to
    distances(index)                   # run-count distance of every pair of genomes
    save_index(index, "collection.npz");  index = load_index("collection.npz")

Text. Terminators sort before all bases, in genome order. With
both_strands=True (the default) the reverse complement of a genome is a
sequence of its own, so sequences 2i and 2i+1 are genome i.

SA-IS (Nong, Zhang and Chan 2011). A suffix is S-type if it is smaller than
the suffix after it, else L-type, and an S position with an L position on its
left is an LMS position. The LMS substrings are sorted by one induced sort and
numbered; if two share a number the text of numbers is solved recursively. A
second induced sort from the sorted LMS suffixes gives the suffix array.

Run-length store. One byte per run: the character in the low 3 bits, the
length minus one in the high 5 (a longer run takes several bytes). Rows are
grouped in blocks of BLOCK, and a run is split where it crosses into the next
block. start[b] is the first run byte of block b and occ[b, c] the number of c
before block b. rank(c, i), the number of c in the first i rows, reads occ and
walks the run bytes of one block.

Backward search. The rows whose suffixes start with a pattern are one range
[lo, hi). Putting character c in front of the pattern gives

    lo = C[c] + rank(c, lo)        hi = C[c] + rank(c, hi)

where C[c] (first[c] in the code) is the number of BWT characters smaller
than c.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from data import joined, revcomp, symbols, top_voted

SYMBOLS = "$ACGT"        
LIMIT = 2**31 - 1        # longest text, with a sentinel, that 32-bit positions can hold
BLOCK = 256              # rows per block of the run-length BWT
MAX_LENGTH = 32          # longest run one byte can hold
DEFAULT_MIN_LENGTH = 20  # shortest matching piece of a read that votes


def with_reverse_strands(genomes):
    sequences = []
    for g in genomes:
        sequences.append(g)
        sequences.append(revcomp(g))
    return sequences


def encode_text(genomes, both_strands=True):
    
    if both_strands:
        genomes = with_reverse_strands(genomes)
    d = len(genomes)
    n = sum(len(g) for g in genomes) + d
    sym = np.zeros(n, dtype=np.uint8)
    doc = np.zeros(n, dtype=np.uint8 if d <= 256 else np.uint16)
    pos = 0
    for i, g in enumerate(genomes):
        codes = symbols(g)
        if not codes.all():
            raise ValueError(f"genome {i} contains characters outside ACGT")
        sym[pos : pos + len(g)] = codes
        doc[pos : pos + len(g) + 1] = i
        pos += len(g) + 1
    return sym, doc


def count_runs(bwt):
    return int(len(bwt) > 0) + int(np.count_nonzero(bwt[1:] != bwt[:-1]))


# First row of each character's bucket.
@njit(cache=True)
def _bucket_heads(counts, heads):
    total = 0
    for c in range(len(counts)):
        heads[c] = total
        total += counts[c]


# Last row of each character's bucket.
@njit(cache=True)
def _bucket_tails(counts, tails):
    total = 0
    for c in range(len(counts)):
        total += counts[c]
        tails[c] = total - 1


# Given some suffixes already in sa (the rest -1), place every L-type suffix
# in a left-to-right pass, then every S-type suffix in a right-to-left pass.
@njit(cache=True)
def _induce(text, s_type, counts, pointer, sa):
    n = len(text)
    _bucket_heads(counts, pointer)
    for i in range(n):
        j = sa[i] - 1
        if j >= 0 and not s_type[j]:
            c = text[j]
            sa[pointer[c]] = j
            pointer[c] += 1
    _bucket_tails(counts, pointer)
    for i in range(n - 1, -1, -1):
        j = sa[i] - 1
        if j >= 0 and s_type[j]:
            c = text[j]
            sa[pointer[c]] = j
            pointer[c] -= 1


# Whether the LMS substrings starting at a and b are equal (same
# characters and same types, up to and including the next LMS position).
@njit(cache=True)
def _same_lms_substring(text, s_type, a, b):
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


# Fill sa with the suffix array of text. text holds integers in [0, alphabet);
# its last character must be 0 and appear nowhere else.
@njit(cache=True)
def _sais(text, alphabet, sa):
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
    _bucket_tails(counts, pointer)
    lms_count = 0
    for i in range(1, n):
        if s_type[i] and not s_type[i - 1]:
            c = text[i]
            sa[pointer[c]] = i
            pointer[c] -= 1
            lms_count += 1
    _induce(text, s_type, counts, pointer, sa)

    # 3. number the LMS substrings in sorted order; name[p] for LMS position p
    name = np.full(n, -1, dtype=sa.dtype)
    names = 0
    previous = -1
    for i in range(n):
        p = sa[i]
        if p > 0 and s_type[p] and not s_type[p - 1]:
            if previous >= 0 and not _same_lms_substring(text, s_type, previous, p):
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
        _sais(reduced, names, reduced_sa)

    # 4. LMS suffixes in their true order, then induce everything else
    sa[:] = -1
    _bucket_tails(counts, pointer)
    for i in range(lms_count - 1, -1, -1):
        p = lms_position[reduced_sa[i]]
        c = text[p]
        sa[pointer[c]] = p
        pointer[c] -= 1
    _induce(text, s_type, counts, pointer, sa)


# Suffix array of the collection text that encode_text returns.
def suffix_array(sym, sequence):
    n = len(sym)
    d = int(sequence.max()) + 1
    width = np.int32 if n + 1 <= LIMIT else np.int64  # 32-bit if it holds every position
    # 0 = final sentinel, 1..d = terminator of sequence 0..d-1, then A, C, G, T
    text = np.empty(n + 1, dtype=width)
    text[:n] = sym
    text[:n] += d
    ends = np.flatnonzero(sym == 0)
    text[ends] = sequence[ends].astype(width) + 1
    text[n] = 0
    sa = np.empty(n + 1, dtype=width)
    _sais(text, np.int64(d + 5), sa)
    return sa[1:]  # row 0 is the sentinel's own suffix


# Returns (bwt, doc), built with SA-IS: bwt is one uint8 per row (0 for '$',
# 1-4 for A, C, G, T) and doc[row] is the genome that row's suffix starts in.
def build_bwt(genomes, both_strands=True):
    sym, sequence = encode_text(genomes, both_strands)
    sa = suffix_array(sym, sequence)
    doc = sequence[sa] >> 1 if both_strands else sequence[sa]
    # The character before position 0 wraps around to the last terminator, and
    # the character before any other sequence start is a terminator too, so
    # both come out as '$'.
    sa -= 1
    return sym[sa], doc


# The run bytes of the BWT; fills start and occ (see the module docstring).
@njit(cache=True)
def _encode_runs(bwt, start, occ, block):
    n = len(bwt)
    pieces = 0
    i = 0
    while i < n:
        limit = min(n, (i // block + 1) * block, i + MAX_LENGTH)
        j = i + 1
        while j < limit and bwt[j] == bwt[i]:
            j += 1
        pieces += 1
        i = j
    runs = np.empty(pieces, dtype=np.uint8)
    running = np.zeros(5, dtype=occ.dtype)
    k = 0
    i = 0
    while i < n:
        if i % block == 0:
            start[i // block] = k
            occ[i // block, :] = running
        c = bwt[i]
        limit = min(n, (i // block + 1) * block, i + MAX_LENGTH)
        j = i + 1
        while j < limit and bwt[j] == c:
            j += 1
        runs[k] = c | ((j - i - 1) << 3)
        running[c] += j - i
        k += 1
        i = j
    if n % block == 0:
        start[n // block] = k
        occ[n // block, :] = running
    return runs


# Number of c in the first i rows of the BWT; store is (runs, start, occ, block).
@njit(cache=True)
def _rank(store, c, i):
    runs, start, occ, block = store
    b = i // block
    count = np.int64(occ[b, c])
    row = b * block
    k = np.int64(start[b])
    while row < i:
        byte = runs[k]
        length = (byte >> 3) + 1
        if (byte & 7) == c:
            count += min(length, i - row)
        row += length
        k += 1
    return count


@dataclass
class BwtIndex:
    """The arrays of the index. Make one with build_index or load_index.

    runs, start, occ   the run-length BWT and its block table
    doc                the genome of every row (the document array)
    first              the C array: first[c] = BWT characters smaller than c, first[5] = rows
    """

    runs: np.ndarray
    start: np.ndarray
    occ: np.ndarray
    doc: np.ndarray
    first: np.ndarray
    num_genomes: int
    both_strands: bool


# Make the index from a BWT (one uint8 per row, 0 for '$', 1-4 for A, C, G, T) and its document array.
def index_from_bwt(bwt, doc, num_genomes, both_strands=True):
    counts = np.bincount(bwt, minlength=5).astype(np.int64)
    first = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    blocks = len(bwt) // BLOCK + 1
    # counts are 32-bit if that can count the rows of this BWT
    count_type = np.uint32 if len(bwt) < 2**32 else np.int64
    start = np.zeros(blocks, dtype=count_type)
    occ = np.zeros((blocks, 5), dtype=count_type)
    runs = _encode_runs(bwt, start, occ, BLOCK)
    return BwtIndex(runs, start, occ, doc, first, num_genomes, both_strands)


# Build the index of a list of ACGT strings: SA-IS, then the run-length store.
def build_index(genomes, both_strands=True):
    bwt, doc = build_bwt(genomes, both_strands)
    return index_from_bwt(bwt, doc, len(genomes), both_strands)


def _store(index):
    return index.runs, index.start, index.occ, BLOCK


# Number of BWT character c (0 for '$', 1-4 for A, C, G, T) in the first i rows.
def rank(index, c, i):
    return int(_rank(_store(index), c, i))


# The BWT again as one uint8 per row, decoded from the runs.
def plain_bwt(index):
    return np.repeat(index.runs & 7, (index.runs >> 3).astype(np.int64) + 1)


# Bytes the index keeps: run bytes, block table, document array and C array.
def index_bytes(index):
    arrays = (index.runs, index.start, index.occ, index.doc, index.first)
    return sum(int(array.nbytes) for array in arrays)


# The row range after putting character c in front of the pattern.
@njit(cache=True)
def _extend(store, first, c, lo, hi):
    return first[c] + _rank(store, c, lo), first[c] + _rank(store, c, hi)


# Row range [lo, hi) of the suffixes that start with pattern; (0, 0) if it does not occur.
@njit(cache=True)
def _search(store, first, pattern):
    lo, hi = 0, first[5]
    for k in range(len(pattern) - 1, -1, -1):
        c = pattern[k]
        if c == 0:
            return 0, 0
        lo, hi = _extend(store, first, c, lo, hi)
        if lo >= hi:
            return 0, 0
    return lo, hi


# Row range (lo, hi) of the suffixes that start with the pattern, a string;
# (0, 0) if it does not occur or holds a character outside ACGT.
def search(index, pattern):
    lo, hi = _search(_store(index), index.first, symbols(pattern))
    return int(lo), int(hi)


# Occurrences of the pattern in the indexed text (both strands when both are indexed).
def count(index, pattern):
    lo, hi = search(index, pattern)
    return hi - lo


# Sorted list of the genomes that contain the pattern (on either strand when both are indexed).
def genomes_with(index, pattern):
    lo, hi = search(index, pattern)
    return np.unique(index.doc[lo:hi]).tolist()


# Add the votes of one read to votes[genome]. seen[g] == stamp marks genomes already counted
# for the current piece. Returns (bases in pieces that voted, next unused stamp).
@njit(cache=True)
def _vote(store, first, doc, pattern, min_length, votes, seen, stamp):
    matched = 0
    end = len(pattern)  # the piece being grown is pattern[begin:end]
    while end > 0:
        lo, hi = 0, first[5]
        begin = end
        while begin > 0 and pattern[begin - 1] != 0:
            new_lo, new_hi = _extend(store, first, pattern[begin - 1], lo, hi)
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


# Votes for every read; read i is codes[offsets[i]:offsets[i + 1]].
@njit(cache=True)
def _vote_all(store, first, doc, codes, offsets, d, min_length):
    reads = len(offsets) - 1
    votes = np.zeros((reads, d), dtype=np.int64)
    matched = np.zeros(reads, dtype=np.int64)
    seen = np.zeros(d, dtype=np.int64)
    stamp = 0
    for i in range(reads):
        matched[i], stamp = _vote(store, first, doc, codes[offsets[i]:offsets[i + 1]], min_length,
                                  votes[i], seen, stamp)
    return votes, matched


# Returns (votes, matched), both int64: votes[i, g] = bases of read i in pieces of at least
# min_length that occur in genome g; matched[i] = bases of read i in such pieces.
def votes(index, reads, min_length=DEFAULT_MIN_LENGTH):
    if not reads:
        return np.zeros((0, index.num_genomes), dtype=np.int64), np.zeros(0, dtype=np.int64)
    codes, offsets = joined(reads, symbols)  # A, C, G, T -> 1..4 as in the BWT; anything else 0
    return _vote_all(_store(index), index.first, index.doc, codes, offsets, index.num_genomes, min_length)


# For each read, the sorted list of genomes that tie for the most votes; [] if no piece of it voted.
def assign(index, reads, min_length=DEFAULT_MIN_LENGTH):
    return top_voted(votes(index, reads, min_length)[0])


# runs[g, h] = runs of the (g, h) BWT that begin at a row of genome g;
# runs[g, g] = runs of genome g alone.
@njit(cache=True)
def _pair_runs(bwt, doc, d):
    runs = np.zeros((d, d), dtype=np.int64)
    last_row = np.full(d, -1, dtype=np.int64)
    last_chr = np.zeros(d, dtype=np.uint8)
    for i in range(len(bwt)):
        g = doc[i]
        c = bwt[i]
        own_row = last_row[g]
        own_chr = last_chr[g]
        for h in range(d):
            # previous row among genomes g and h
            if last_row[h] > own_row:
                prev_row, prev_chr = last_row[h], last_chr[h]
            else:
                prev_row, prev_chr = own_row, own_chr
            if prev_row < 0 or prev_chr != c:
                runs[g, h] += 1
        last_row[g] = i
        last_chr[g] = c
    return runs


# Run counts of every pair from one pass over the plain BWT and document
# array (as build_bwt returns). Returns a symmetric int64 matrix R: R[a, b] =
# runs in the BWT of genomes a and b alone; R[a, a] = runs of genome a alone.
def pairwise_runs(bwt, doc, num_genomes):
    part = _pair_runs(bwt, doc.astype(np.int64), num_genomes)
    total = part + part.T
    np.fill_diagonal(total, np.diag(part))
    return total


# The distance matrix of a run-count matrix (as pairwise_runs returns), 0 on the diagonal.
def run_distance(runs):
    own = np.diag(runs)
    distance = (runs - np.maximum.outer(own, own)) / np.minimum.outer(own, own)
    np.fill_diagonal(distance, 0.0)
    return distance


# The run-count distance of every pair of genomes in the index.
def distances(index):
    return run_distance(pairwise_runs(plain_bwt(index), index.doc, index.num_genomes))


# Write the index to one uncompressed .npz file, adding ".npz" if missing. Returns the path written.
def save_index(index, path):
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_name(path.name + ".npz")
    meta = {"num_genomes": index.num_genomes, "both_strands": index.both_strands}
    with open(path, "wb") as fh:
        np.savez(fh, doc=index.doc, first=index.first, meta=np.array(json.dumps(meta)),
                 bwt_runs=index.runs, bwt_start=index.start, bwt_occ=index.occ)
    return path


# Read an index written by save_index.
def load_index(path):
    with np.load(path) as data:
        meta = json.loads(str(data["meta"]))
        return BwtIndex(data["bwt_runs"], data["bwt_start"], data["bwt_occ"], data["doc"], data["first"],
                        meta["num_genomes"], meta["both_strands"])
