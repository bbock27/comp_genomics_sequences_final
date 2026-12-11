"""The BWT index of a genome collection, as plain functions.

    index = build_index(genomes)       # genomes: a list of ACGT strings
    assign(index, reads)               # for each read, the genomes it belongs to
    distances(index)                   # run-count distance of every pair of genomes
    save_index(index, "collection.npz");  index = load_index("collection.npz")

The index keeps the BWT (run-length encoded, with its rank table), the
document array and the C array. No suffix array is stored and no positions
are reported.


The text
--------

The collection is the concatenation  G0 $0 G1 $1 ... , where every genome has
its own terminator and terminators sort before all bases, in genome order.
Because each terminator is unique, comparing two suffixes never reads past the
first terminator, so a suffix is ordered by the rest of its own genome only.
The similarity sweep relies on what follows from that: the suffix order of any
sub-collection is the full order with the other genomes' rows removed.

A genome and its reverse complement are the same molecule, but as strings they
share nothing. With both_strands=True (the default) every genome is followed
by its reverse complement as a sequence of its own, with its own terminator
(genome i becomes sequences 2i and 2i+1, as in ropebwt3). The document array
names the genome whichever strand the row is on, so a read from the minus
strand or an inverted segment is still found.

    bwt   uint8 per row: 0 for '$', 1-4 for A, C, G, T. The character before
          each suffix; a suffix at the start of a sequence gets '$'.
    doc   the genome each row's suffix starts in (the document array)


Building: SA-IS
---------------

SA-IS (Nong, Zhang and Chan 2011) builds the suffix array in time linear in
the length of the text, without any comparison sort. The BWT and document
array are read off it and the suffix array is dropped.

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

SA-IS needs a final character smaller than everything else, so one extra
sentinel is appended and its row is dropped at the end. The big arrays are
32-bit whenever the text is shorter than 2^31 characters and 64-bit otherwise.


The run-length store and rank
-----------------------------

The genomes of a pangenome are near-copies of each other, so suffixes that
share a long context are mostly preceded by the same base, and the BWT is
mostly long runs. It is kept as runs:

    runs        one byte per run: the character in the low 3 bits, the length
                minus one in the high 5. A byte covers 1 to 32 equal
                characters, and a longer run takes several bytes.
    start[b]    where the first run byte of block b (BLOCK rows) is
    occ[b, c]   the number of c in all rows before block b

A run never crosses from one block into the next. It is split there, which
costs at most one extra byte per block. rank(c, i), the number of c in the
first i rows, reads the block's counts and then walks the block's run bytes
up to row i. The plain BWT is not kept; plain_bwt rebuilds it when the
similarity sweep needs it. The document array is not compressed. It has one
entry per row and is most of the index.


Backward search
---------------

The rows whose suffixes start with a pattern P are one contiguous range
[lo, hi). Starting from all rows (the empty pattern), each character c put in
front of the pattern narrows the range with

    lo = C[c] + rank(c, lo)        hi = C[c] + rank(c, hi)

where C[c] (first[c] in the code) is the number of BWT characters smaller
than c. A pattern of length m costs 2m rank operations, whatever the size of
the collection. The pattern occurs hi - lo times, and the genomes that contain
it are the distinct values of doc[lo:hi]. A pattern holds only A, C, G, T and
every terminator is a different character, so a match cannot run from one
sequence into the next.


Read voting
-----------

A read without errors is one backward search. A read with errors has no exact
match, so it is cut into the pieces that do match:

1. Search backward from the end of the read for as long as the range is not
   empty. That gives the longest suffix of the read that occurs somewhere.
2. If it is at least min_length long, every genome in its range gets as many
   votes as the piece has bases.
3. Skip the base that could not be added (for a substitution error, that is
   the wrong base) and start again from the base before it.

The read is assigned to every genome that ties for the most votes. A read
that matches end to end gives all its votes in one piece, so the result is
then exactly the set of genomes that contain it.


Similarity from run counts
--------------------------

For genomes A and B, let r(A,B) be the number of runs in the BWT of the two
alone. Similar genomes put matching characters next to each other in the BWT,
so they add few runs:

    A and B identical   r(A,B) is about r(A)
    A and B unrelated   r(A,B) is about r(A) + r(B)

    distance = (r(A,B) - max(r(A), r(B))) / min(r(A), r(B))

which is about 0 for identical genomes and about 1 for unrelated ones. With
both strands, r(A) is the run count of A and its reverse complement and
r(A,B) that of all four sequences.

One BWT of the whole collection gives every pair (pairwise_runs): the BWT of
a pair is the collection's BWT with the other genomes' rows deleted, so in
one pass over the rows, for the row's genome g and each other genome h, the
previous row of the (g, h) pair is whichever of g and h appeared most
recently.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from data import joined, revcomp, symbols, top_voted

SYMBOLS = "$ACGT"        # the character of each BWT value 0..4
LIMIT = 2**31 - 1        # longest text, with a sentinel, that 32-bit positions can hold
BLOCK = 256              # rows per block of the run-length BWT
MAX_LENGTH = 32          # longest run one byte can hold
DEFAULT_MIN_LENGTH = 20  # shortest matching piece of a read that votes


# ============================================================ the text

def with_reverse_strands(genomes):
    """Every genome followed by its reverse complement."""
    sequences = []
    for g in genomes:
        sequences.append(g)
        sequences.append(revcomp(g))
    return sequences


def encode_text(genomes, both_strands=True):
    """Concatenate the sequences with terminators.

    Returns (sym, sequence): the symbol (0 = terminator, 1-4 = ACGT) and the
    sequence index of every text position. The sequences are the genomes, or
    with both_strands each genome followed by its reverse complement, so that
    sequence s belongs to genome s // 2. Raises ValueError if a genome holds a
    character outside ACGT.
    """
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
    """Number of maximal runs of equal characters in a plain BWT."""
    return int(len(bwt) > 0) + int(np.count_nonzero(bwt[1:] != bwt[:-1]))


# ============================================================ SA-IS

@njit(cache=True)
def _bucket_heads(counts, heads):
    """First row of each character's bucket."""
    total = 0
    for c in range(len(counts)):
        heads[c] = total
        total += counts[c]


@njit(cache=True)
def _bucket_tails(counts, tails):
    """Last row of each character's bucket."""
    total = 0
    for c in range(len(counts)):
        total += counts[c]
        tails[c] = total - 1


@njit(cache=True)
def _induce(text, s_type, counts, pointer, sa):
    """Given some suffixes already in sa (the rest -1), place every L-type
    suffix and then every S-type suffix.

    A suffix is placed when the suffix one position to its right is visited:
    L-type suffixes fill their buckets from the front in a left-to-right
    pass, S-type suffixes fill theirs from the back in a right-to-left pass.
    """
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


@njit(cache=True)
def _same_lms_substring(text, s_type, a, b):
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


@njit(cache=True)
def _sais(text, alphabet, sa):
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


def suffix_array(sym, sequence):
    """Suffix array of the collection text that encode_text returns. Only
    build_bwt uses it; it is never stored."""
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


def build_bwt(genomes, both_strands=True):
    """The BWT and document array of the collection, built with SA-IS.

    Returns (bwt, doc): bwt is one uint8 per row (0 for '$', 1-4 for A, C, G,
    T) and doc[row] is the genome that row's suffix starts in, 0-based, on
    either strand. With both_strands the text has two sequences per genome.
    """
    sym, sequence = encode_text(genomes, both_strands)
    sa = suffix_array(sym, sequence)
    doc = sequence[sa] >> 1 if both_strands else sequence[sa]
    # The character before position 0 wraps around to the last terminator, and
    # the character before any other sequence start is a terminator too, so
    # both come out as '$'.
    sa -= 1
    return sym[sa], doc


# ============================================================ run-length store and rank

@njit(cache=True)
def _encode_runs(bwt, start, occ, block):
    """The run bytes of the BWT; fills start and occ (see the module docstring)."""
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


@njit(cache=True)
def _rank(store, c, i):
    """Number of c in the first i rows of the BWT; store is (runs, start, occ, block)."""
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

    runs, start, occ   the run-length encoded BWT and its block table
    doc                the genome of every row (the document array)
    first              the C array: first[c] = number of BWT characters
                       smaller than c (c = 0..4), and first[5] = rows
    num_genomes        genomes in the collection
    both_strands       whether reverse complements were indexed too
    """

    runs: np.ndarray
    start: np.ndarray
    occ: np.ndarray
    doc: np.ndarray
    first: np.ndarray
    num_genomes: int
    both_strands: bool


def index_from_bwt(bwt, doc, num_genomes, both_strands=True):
    """Make the index from a BWT and document array, whichever builder made
    them. bwt is one uint8 per row (0 for '$', 1-4 for A, C, G, T)."""
    counts = np.bincount(bwt, minlength=5).astype(np.int64)
    first = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    blocks = len(bwt) // BLOCK + 1
    # counts are 32-bit if that can count the rows of this BWT
    count_type = np.uint32 if len(bwt) < 2**32 else np.int64
    start = np.zeros(blocks, dtype=count_type)
    occ = np.zeros((blocks, 5), dtype=count_type)
    runs = _encode_runs(bwt, start, occ, BLOCK)
    return BwtIndex(runs, start, occ, doc, first, num_genomes, both_strands)


def build_index(genomes, both_strands=True):
    """Build the index of a list of ACGT strings: SA-IS, then the run-length
    store. With both_strands (the default) every genome is indexed together
    with its reverse complement."""
    bwt, doc = build_bwt(genomes, both_strands)
    return index_from_bwt(bwt, doc, len(genomes), both_strands)


def _store(index):
    return index.runs, index.start, index.occ, BLOCK


def rank(index, c, i):
    """Number of BWT character c (0 for '$', 1-4 for A, C, G, T) in the first i rows."""
    return int(_rank(_store(index), c, i))


def plain_bwt(index):
    """The BWT again as one uint8 per row, decoded from the runs."""
    return np.repeat(index.runs & 7, (index.runs >> 3).astype(np.int64) + 1)


def index_bytes(index):
    """Bytes the index keeps: run bytes, block table, document array and C array."""
    arrays = (index.runs, index.start, index.occ, index.doc, index.first)
    return sum(int(array.nbytes) for array in arrays)


# ============================================================ backward search

@njit(cache=True)
def _extend(store, first, c, lo, hi):
    """The row range after putting character c in front of the pattern."""
    return first[c] + _rank(store, c, lo), first[c] + _rank(store, c, hi)


@njit(cache=True)
def _search(store, first, pattern):
    """Row range [lo, hi) of the suffixes that start with pattern; lo == hi if
    it does not occur. first[5] is the number of rows."""
    lo, hi = 0, first[5]
    for k in range(len(pattern) - 1, -1, -1):
        c = pattern[k]
        if c == 0:
            return 0, 0
        lo, hi = _extend(store, first, c, lo, hi)
        if lo >= hi:
            return 0, 0
    return lo, hi


def search(index, pattern):
    """Row range (lo, hi) of the suffixes that start with the pattern, a
    string. hi - lo is the number of times it occurs; (0, 0) if it does not
    occur or holds a character outside ACGT."""
    lo, hi = _search(_store(index), index.first, symbols(pattern))
    return int(lo), int(hi)


def count(index, pattern):
    """Number of occurrences of the pattern in the indexed text (both strands
    of every genome when both are indexed)."""
    lo, hi = search(index, pattern)
    return hi - lo


def genomes_with(index, pattern):
    """Sorted list of the genomes that contain the pattern (on either strand
    when both are indexed)."""
    lo, hi = search(index, pattern)
    return np.unique(index.doc[lo:hi]).tolist()


# ============================================================ read voting

@njit(cache=True)
def _vote(store, first, doc, pattern, min_length, votes, seen, stamp):
    """Add the votes of one read to votes[genome]; see "Read voting" above.

    seen[g] == stamp marks genomes already counted for the current piece.
    Returns (bases in pieces that voted, next unused stamp).
    """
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


@njit(cache=True)
def _vote_all(store, first, doc, codes, offsets, d, min_length):
    """Votes for every read. codes holds all reads end to end; read i is
    codes[offsets[i]:offsets[i + 1]]."""
    reads = len(offsets) - 1
    votes = np.zeros((reads, d), dtype=np.int64)
    matched = np.zeros(reads, dtype=np.int64)
    seen = np.zeros(d, dtype=np.int64)
    stamp = 0
    for i in range(reads):
        matched[i], stamp = _vote(store, first, doc, codes[offsets[i]:offsets[i + 1]], min_length,
                                  votes[i], seen, stamp)
    return votes, matched


def votes(index, reads, min_length=DEFAULT_MIN_LENGTH):
    """Votes of a list of reads (strings). Returns (votes, matched), both
    int64: votes[i, g] = bases of read i in matching pieces that occur in
    genome g; matched[i] = bases of read i in pieces of at least min_length."""
    if not reads:
        return np.zeros((0, index.num_genomes), dtype=np.int64), np.zeros(0, dtype=np.int64)
    codes, offsets = joined(reads, symbols)  # A, C, G, T -> 1..4 as in the BWT; anything else 0
    return _vote_all(_store(index), index.first, index.doc, codes, offsets, index.num_genomes, min_length)


def assign(index, reads, min_length=DEFAULT_MIN_LENGTH):
    """For each read, the sorted list of genomes that tie for the most votes
    ([] if no piece of the read matched)."""
    return top_voted(votes(index, reads, min_length)[0])


# ============================================================ similarity

@njit(cache=True)
def _pair_runs(bwt, doc, d):
    """runs[g, h] = runs of the (g, h) BWT that begin at a row of genome g;
    runs[g, g] = runs of genome g alone."""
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


def pairwise_runs(bwt, doc, num_genomes):
    """Run counts of every pair from one pass over the collection's BWT, on
    one core. bwt and doc are the plain arrays build_bwt returns. Returns a
    symmetric int64 matrix R: R[a, b] = runs in the BWT of genomes a and b
    alone; R[a, a] = runs in the BWT of genome a alone."""
    part = _pair_runs(bwt, doc.astype(np.int64), num_genomes)
    total = part + part.T
    np.fill_diagonal(total, np.diag(part))
    return total


def run_distance(runs):
    """The distance matrix of a run-count matrix (as pairwise_runs returns):
    (r(A,B) - max(r(A), r(B))) / min(r(A), r(B)) for every pair, 0 on the
    diagonal. About 0 for identical genomes, about 1 for unrelated ones."""
    own = np.diag(runs)
    distance = (runs - np.maximum.outer(own, own)) / np.minimum.outer(own, own)
    np.fill_diagonal(distance, 0.0)
    return distance


def distances(index):
    """The run-count distance of every pair of genomes in the index."""
    return run_distance(pairwise_runs(plain_bwt(index), index.doc, index.num_genomes))


# ============================================================ files

def save_index(index, path):
    """Write the index to one uncompressed .npz file, adding ".npz" to the
    path if it is missing. The file holds the arrays the index has in memory.
    Returns the path written."""
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_name(path.name + ".npz")
    meta = {"num_genomes": index.num_genomes, "both_strands": index.both_strands}
    with open(path, "wb") as fh:
        np.savez(fh, doc=index.doc, first=index.first, meta=np.array(json.dumps(meta)),
                 bwt_runs=index.runs, bwt_start=index.start, bwt_occ=index.occ)
    return path


def load_index(path):
    """Read an index written by save_index. Nothing is rebuilt or recounted."""
    with np.load(path) as data:
        meta = json.loads(str(data["meta"]))
        return BwtIndex(data["bwt_runs"], data["bwt_start"], data["bwt_occ"], data["doc"], data["first"],
                        meta["num_genomes"], meta["both_strands"])
