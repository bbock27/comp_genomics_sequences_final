"""The BWT index: the BWT of the collection, the document array, and the C array.

C[c]   (first[c]) the number of BWT characters smaller than c. Rows
       C[c] .. C[c+1]-1 hold the suffixes that start with c.
doc    the genome of every row

With both strands indexed (the default) a pattern is found on whichever
strand it occurs, and doc names the genome either way. No suffix array is
stored and no positions are reported.

BwtIndex is the index: building, searching, read assignment, distances,
saving and loading. It has one subclass for each way of keeping the BWT, and
a subclass says only how the BWT is kept and how rank reads it:

    PlainBwtIndex       "baseline": one byte per row, checkpoints every 64 rows
    RunLengthBwtIndex   "run_length": one byte per run, a table per 256 rows

Both hold the same BWT and document array and give the same answers; they
differ in time and memory (python -m experiments.index_steps PATH_TO_ROPEBWT3).
Any builder function from construction/ works with either. Every array is as
narrow as the collection allows.

The inner loops are numba functions, which cannot be methods, so they sit in
this file above the class and the methods hand them the index's arrays and
the subclass's rank function.

    index = RunLengthBwtIndex.build(genomes)             # or builder=bwt_insertion
    index.assign(reads)       # for each read, the genomes it belongs to
    index.distances()         # run-count distance of every pair of genomes
    index.save("collection.npz")
    index = BwtIndex.load("collection.npz")              # comes back as the class that was saved

Building is the expensive part, so an index can be saved to one uncompressed
.npz file and loaded back without rebuilding or recounting anything. The
file holds the same arrays the index holds in memory.


Search
------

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


Similarity
----------

For genomes A and B, let n be the length of the two-genome collection and r
the number of runs in its BWT. Similar genomes put matching characters next
to each other in the BWT, so they add few runs:

    A and B identical   r(A,B) is about r(A)
    A and B unrelated   r(A,B) is about r(A) + r(B)

Two measures are reported per pair, and for both lower means more similar:

r_over_n   r(A,B) / n(A,B), the raw measure
distance   (r(A,B) - max(r(A), r(B))) / min(r(A), r(B))
           About 0 for identical genomes and about 1 for unrelated ones. It
           takes out the part of r/n that only reflects how repetitive each
           genome is on its own.

pairs.tsv also has n_over_r = n(A,B) / r(A,B), the average run length. It is
the reciprocal of r_over_n, so there higher means more similar.

By default every genome is indexed together with its reverse complement (see
text.py). Then r(A) is the run count of A and its reverse complement, and
r(A,B) that of all four sequences, so a genome still comes out similar to a
relative that is reverse-complemented or partly inverted. --forward-only
gives the forward-strand numbers we had before.

There are two ways to get the run counts (BwtIndex.similarity_by picks one by
name, --method on the command line). Each runs on one core or on several
(--workers), and both give the same numbers.

    sweep   One BWT is built for the whole collection. The BWT of any pair
            is that BWT with the other genomes' rows deleted (see text.py),
            so one pass over the rows gives the run count of every pair: for
            the row's genome g and each other genome h, the previous row of
            the (g, h) pair is whichever of g and h appeared most recently.
            On several cores the rows are cut into chunks. A quick serial
            pass records, for every genome, the row and character where it
            last appeared before each chunk. The chunks are then counted
            independently and added up.
    naive   A separate BWT for every pair of genomes. This is the baseline
            for timing and an independent check of sweep. On several cores
            the BWTs are built in separate processes. Each task carries the
            text of its own pair, so a worker only holds one pair.
"""

import json
import multiprocessing
import sys
import time
from pathlib import Path

import numba
import numpy as np
from numba import njit, prange

from ..data.seq import joined, symbols
from ..scoring import top_voted
from .construction import DEFAULT_BUILDER, bwt_prefix_doubling
from .stores import BLOCK, STEP, checkpoints, count_type, encode_runs, rank_plain, rank_runs
from .text import EncodedText

DEFAULT_MIN_LENGTH = 20  # shortest matching piece of a read that votes

# the two ways to get the run counts for similarity
METHODS = {
    "sweep": "one BWT of the collection, one pass over its rows",
    "naive": "a separate BWT for every pair of genomes",
}


# ---------------------------------------------------------------- search: the numba loops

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
    """Add the votes of one read to votes[genome]; see "Read assignment" above.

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



def run_distance(runs):
    """(r(A,B) - max(r(A), r(B))) / min(r(A), r(B)) for every pair"""
    own = np.diag(runs)
    distance = (runs - np.maximum.outer(own, own)) / np.minimum.outer(own, own)
    np.fill_diagonal(distance, 0.0)
    return distance


def measures(runs, genomes, both_strands=False):
    """Turn a matrix of run counts (pairs off the diagonal, single genomes on
    it) into lengths, r/n and the normalised distance. both_strands says
    whether the runs were counted with reverse complements indexed, which
    doubles the text."""
    length = np.array([len(g) + 1 for g in genomes], dtype=np.int64)  # with terminator
    if both_strands:
        length *= 2
    n = length[:, None] + length[None, :]
    np.fill_diagonal(n, length)
    return {"runs": runs, "n": n, "r_over_n": runs / n, "n_over_r": n / runs, "distance": run_distance(runs)}


# ---------------------------------------------------------------- sweep: one BWT, one pass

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


def pairwise_runs(bwt, doc, d, workers=1):
    """Symmetric matrix R: R[a, b] = runs in the BWT of genomes a and b;
    R[a, a] = runs in the BWT of genome a alone."""
    doc = doc.astype(np.int64)
    if workers == 1:
        part = _pair_runs(bwt, doc, d)
    else:
        numba.set_num_threads(max(1, min(workers, numba.config.NUMBA_NUM_THREADS)))
        chunks = max(1, min(workers * 4, len(bwt)))  # a few chunks per core evens out the load
        bounds = np.linspace(0, len(bwt), chunks + 1).astype(np.int64)
        part = _pair_runs_parallel(bwt, doc, d, bounds, *_boundary_state(bwt, doc, d, bounds))
    total = part + part.T
    np.fill_diagonal(total, np.diag(part))
    return total


# ---------------------------------------------------------------- the same pass on several cores

@njit(cache=True)
def _boundary_state(bwt, doc, d, bounds):
    """For each chunk start, the row and character where every genome was last
    seen before it (-1 if not yet seen)."""
    chunks = len(bounds) - 1
    rows = np.full((chunks, d), -1, dtype=np.int64)
    chars = np.zeros((chunks, d), dtype=np.uint8)
    last_row = np.full(d, -1, dtype=np.int64)
    last_chr = np.zeros(d, dtype=np.uint8)
    for c in range(chunks):
        rows[c, :] = last_row
        chars[c, :] = last_chr
        for i in range(bounds[c], bounds[c + 1]):
            last_row[doc[i]] = i
            last_chr[doc[i]] = bwt[i]
    return rows, chars


@njit(parallel=True, cache=True)
def _pair_runs_parallel(bwt, doc, d, bounds, start_rows, start_chars):
    """The counting loop of _pair_runs, run on every chunk in parallel. Each
    chunk starts from the state that _boundary_state recorded for it."""
    chunks = len(bounds) - 1
    partial = np.zeros((chunks, d, d), dtype=np.int64)
    for c in prange(chunks):
        runs = np.zeros((d, d), dtype=np.int64)
        last_row = start_rows[c].copy()
        last_chr = start_chars[c].copy()
        for i in range(bounds[c], bounds[c + 1]):
            g = doc[i]
            ch = bwt[i]
            own_row = last_row[g]
            own_chr = last_chr[g]
            for h in range(d):
                if last_row[h] > own_row:
                    prev_row, prev_chr = last_row[h], last_chr[h]
                else:
                    prev_row, prev_chr = own_row, own_chr
                if prev_row < 0 or prev_chr != ch:
                    runs[g, h] += 1
            last_row[g] = i
            last_chr[g] = ch
        partial[c] = runs
    return partial.sum(axis=0)


# ---------------------------------------------------------------- similarity: one BWT per pair

def _count_pair(task):
    """Runs in the BWT of genomes a and b (or of genome a alone when a == b)."""
    a, b, text, builder = task
    return a, b, builder(text).runs


def _tasks(text, builder):
    """One task per pair, and one per single genome for the diagonal. Each
    carries the encoded text of its pair, cut from the collection's text, so
    a worker needs nothing else."""
    for a in range(text.num_genomes):
        for b in range(a, text.num_genomes):
            yield a, b, text.subset([a] if a == b else [a, b]), builder


# ---------------------------------------------------------------- the index

class BwtIndex:
    """Everything the index does, except how the BWT is kept. A subclass gives

        rank        a numba function rank(parts, c, i): the number of c in the first i rows
        keep(bwt)   the arrays it keeps for a plain BWT, by name
        parts()     the tuple of arrays rank reads
        bwt         the plain BWT again, one uint8 per row
    """

    rank = None

    def __init__(self, kept, doc, first, num_genomes, both_strands):
        self.kept = kept  # {name: array}, how this class keeps the BWT
        self.doc = doc
        self.first = first  # first[c] = C[c]; first[5] = rows
        self.num_genomes = num_genomes
        self.both_strands = both_strands
        self.min_length = DEFAULT_MIN_LENGTH  # votes and assign use this unless given another

    # ------------------------------------------------------------ making one

    @classmethod
    def build(cls, genomes, both_strands=True, builder=DEFAULT_BUILDER):
        """Build the index with a builder function from construction/. Call it
        on a subclass, which decides how the BWT is kept."""
        built = builder(EncodedText.from_genomes(genomes, both_strands))
        counts = np.bincount(built.bwt, minlength=5).astype(np.int64)
        first = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        return cls(cls.keep(built.bwt), built.doc, first, built.num_genomes, built.both_strands)

    @staticmethod
    def keep(bwt):
        raise NotImplementedError("build a PlainBwtIndex or a RunLengthBwtIndex")

    def parts(self):
        raise NotImplementedError

    @property
    def bwt(self):
        """The plain BWT, one uint8 per row."""
        raise NotImplementedError

    # ------------------------------------------------------------ searching

    def search(self, pattern):
        """Row range [lo, hi) of the pattern; hi - lo is its number of occurrences."""
        lo, hi = search(self.rank, self.parts(), self.first, symbols(pattern))
        return int(lo), int(hi)

    def count(self, pattern):
        lo, hi = self.search(pattern)
        return hi - lo

    def genomes_with(self, pattern):
        """Genomes that contain the pattern (on either strand when both are indexed)."""
        lo, hi = self.search(pattern)
        return np.unique(self.doc[lo:hi]).tolist()

    def votes(self, reads, min_length=None):
        """(votes, matched): votes[i, g] = bases of read i in matching pieces
        that occur in genome g; matched[i] = bases of read i in such pieces."""
        if min_length is None:
            min_length = self.min_length
        if not reads:
            return np.zeros((0, self.num_genomes), dtype=np.int64), np.zeros(0, dtype=np.int64)
        codes, offsets = joined(reads, symbols)  # A, C, G, T -> 1..4 as in the BWT; anything else 0
        return assign_all(self.rank, self.parts(), self.first, self.doc, codes, offsets,
                          self.num_genomes, min_length)

    def assign(self, reads, min_length=None):
        """For each read, the genomes that tie for the most votes ([] if no
        piece of the read matched). "Read assignment" above explains the voting."""
        votes, _matched = self.votes(reads, min_length)
        return top_voted(votes)

    # ------------------------------------------------------------ similarity

    def pairwise_runs(self, workers=1):
        """R[a, b] = runs in the BWT of genomes a and b alone; R[a, a] = runs of genome a."""
        return pairwise_runs(self.bwt, self.doc, self.num_genomes, workers)

    def distances(self, workers=1):
        """The run-count distance of every pair, by the sweep; see "Similarity" above."""
        return run_distance(self.pairwise_runs(workers))

    @staticmethod
    def similarity_sweep(genomes, both_strands=True, builder=bwt_prefix_doubling, workers=1):
        """Run counts, lengths, r/n and normalised distance for every pair, by
        the sweep method. Also returns the collection's run count and length
        and the build and sweep times. Only the BWT and the document array are
        made, no index: similarity does not use rank."""
        start = time.perf_counter()
        built = builder(EncodedText.from_genomes(genomes, both_strands))
        built_at = time.perf_counter()
        runs = pairwise_runs(built.bwt, built.doc, len(genomes), workers)
        swept = time.perf_counter()
        res = measures(runs, genomes, both_strands)
        res["collection_runs"] = built.runs
        res["collection_n"] = int(len(built.bwt))
        res["build_seconds"] = built_at - start
        res["sweep_seconds"] = swept - built_at
        return res

    @staticmethod
    def similarity_naive(genomes, both_strands=True, builder=bwt_prefix_doubling, workers=1, progress=False):
        """The same measures as similarity_sweep, from a separate BWT for every pair."""
        d = len(genomes)
        total = d * (d + 1) // 2
        runs = np.zeros((d, d), dtype=np.int64)
        tasks = _tasks(EncodedText.from_genomes(genomes, both_strands), builder)  # encoded once; every pair is a subset
        pool = multiprocessing.Pool(min(workers, total)) if workers > 1 else None
        results = map(_count_pair, tasks) if pool is None else pool.imap_unordered(_count_pair, tasks)
        for done, (a, b, r) in enumerate(results, 1):
            runs[a, b] = runs[b, a] = r
            if progress and done % 20 == 0:
                print(f"  {done}/{total} BWTs", file=sys.stderr, flush=True)
        if pool is not None:
            pool.terminate()
        return measures(runs, genomes, both_strands)

    @staticmethod
    def similarity_by(method, genomes, both_strands, builder, workers, progress):
        """Run counts and measures of every pair, by the named method. The
        numbers do not depend on the method, the builder or the number of cores."""
        if method == "sweep":
            return BwtIndex.similarity_sweep(genomes, both_strands, builder, workers)
        return BwtIndex.similarity_naive(genomes, both_strands, builder, workers, progress)

    # ------------------------------------------------------------ what it holds

    @property
    def nbytes(self):
        """Bytes the index keeps."""
        return sum(int(array.nbytes) for array in self.kept.values()) + int(self.doc.nbytes) + int(self.first.nbytes)

    # ------------------------------------------------------------ files

    def save(self, path):
        """Write the index to path, adding ".npz" if it is missing. The file
        holds the arrays the index has in memory, uncompressed. Returns the
        path written."""
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_name(path.name + ".npz")
        meta = {"num_genomes": self.num_genomes, "both_strands": self.both_strands}
        arrays = {f"bwt_{name}": array for name, array in self.kept.items()}
        with open(path, "wb") as fh:
            np.savez(fh, doc=self.doc, first=self.first, meta=np.array(json.dumps(meta)), **arrays)
        return path

    @staticmethod
    def load(path):
        """Read an index written by save. Nothing is rebuilt or recounted. The
        names of the saved arrays say which class it was."""
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            kept = {name[4:]: data[name] for name in data.files if name.startswith("bwt_")}
            kind = RunLengthBwtIndex if "runs" in kept else PlainBwtIndex
            return kind(kept, data["doc"], data["first"], meta["num_genomes"], meta["both_strands"])


class PlainBwtIndex(BwtIndex):
    """The baseline: the BWT at one byte per row, with occ checkpoints.

    bwt         one uint8 per row
    occ[b, c]   the number of c in the first b * STEP rows

    rank(c, i) is one table lookup plus at most STEP - 1 characters of the
    BWT.
    """

    rank = staticmethod(rank_plain)

    @staticmethod
    def keep(bwt):
        occ = np.zeros((len(bwt) // STEP + 1, 5), dtype=count_type(bwt))
        checkpoints(bwt, occ, STEP)
        return {"bwt": bwt, "occ": occ}

    def parts(self):
        return self.kept["bwt"], self.kept["occ"], STEP

    @property
    def bwt(self):
        return self.kept["bwt"]


class RunLengthBwtIndex(BwtIndex):
    """The BWT kept as runs.

    The genomes of a pangenome are near-copies of each other, so suffixes
    that share a long context are mostly preceded by the same base, and the
    BWT is mostly long runs.

    runs        one byte per run: the character in the low 3 bits, the length
                minus one in the high 5. A byte covers 1 to 32 equal
                characters, and a longer run takes several bytes.
    start[b]    where the first run byte of block b (BLOCK rows) is
    occ[b, c]   the number of c in all rows before block b

    A run never crosses from one block into the next. It is split there,
    which costs at most one extra byte per block. rank reads the block's
    counts and then walks the block's run bytes up to row i. The plain BWT
    is not kept, so bwt rebuilds it when the similarity sweep needs it.

    This does not shrink the document array, which still has one entry per
    row and is now most of the index.
    """

    rank = staticmethod(rank_runs)

    @staticmethod
    def keep(bwt):
        blocks = len(bwt) // BLOCK + 1
        start = np.zeros(blocks, dtype=count_type(bwt))
        occ = np.zeros((blocks, 5), dtype=count_type(bwt))
        return {"runs": encode_runs(bwt, start, occ, BLOCK), "start": start, "occ": occ}

    def parts(self):
        return self.kept["runs"], self.kept["start"], self.kept["occ"], BLOCK

    @property
    def bwt(self):
        runs = self.kept["runs"]
        return np.repeat(runs & 7, (runs >> 3).astype(np.int64) + 1)


# the name of each version on the command line and in the tables, oldest first
VERSIONS = {"baseline": PlainBwtIndex, "run_length": RunLengthBwtIndex}
