"""The collection text: how genomes become the string that is indexed.

Every way of building the BWT (pangenome.bwt.construction) starts from the
text defined here and returns the two arrays described at the end.

The collection is the concatenation  G0 $0 G1 $1 ... , where every genome has
its own terminator and terminators sort before all bases, in genome order.
Because each terminator is unique, comparing two suffixes never reads past the
first terminator, so a suffix is ordered by the rest of its own genome only.

That gives the property the similarity analysis relies on: the suffix order of
any sub-collection is the full order with the other genomes' rows removed.

Both strands. A genome and its reverse complement are the same molecule, but
as strings they share nothing, so an index of forward strands alone treats a
genome read off the other strand, an inverted segment, or a read from the
minus strand as unrelated sequence. With both_strands=True every genome is
followed by its reverse complement as a sequence of its own (genome i becomes
sequences 2i and 2i+1, as in ropebwt3), each with its own terminator. The
document array then names the genome, whichever strand the row is on, so the
sub-collection property holds for genomes exactly as before.

Outputs (the suffix array itself is only an intermediate and is discarded):

bwt   uint8 per row: 0 for '$', 1-4 for A, C, G, T. The character before
      each suffix; a suffix at the start of a genome gets '$'.
doc   the genome each row's suffix starts in (the document array)
"""

from __future__ import annotations

import numpy as np

SYMBOLS = "$ACGT"
LIMIT = 2**31 - 1  # longest text, with a sentinel, that 32-bit positions can hold
_SYM = np.zeros(256, dtype=np.uint8)
for _i, _c in enumerate("ACGT"):
    _SYM[ord(_c)] = _i + 1


_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def with_reverse_strands(genomes: list[str]) -> list[str]:
    """Every genome followed by its reverse complement."""
    sequences = []
    for g in genomes:
        sequences.append(g)
        sequences.append(g.translate(_COMPLEMENT)[::-1])
    return sequences


def encode(genomes: list[str], both_strands: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate the sequences with terminators.

    Returns (sym, doc): the symbol (0 = terminator, 1-4 = ACGT) and the
    sequence index of every text position. The sequences are the genomes, or
    with both_strands each genome followed by its reverse complement, so that
    sequence s belongs to genome s // 2.
    """
    if both_strands:
        genomes = with_reverse_strands(genomes)
    d = len(genomes)
    n = sum(len(g) for g in genomes) + d
    sym = np.zeros(n, dtype=np.uint8)
    doc = np.zeros(n, dtype=np.uint8 if d <= 256 else np.uint16)
    pos = 0
    for i, g in enumerate(genomes):
        raw = np.frombuffer(g.encode("ascii"), dtype=np.uint8)
        codes = _SYM[raw]
        if not codes.all():
            raise ValueError(f"genome {i} contains characters outside ACGT")
        sym[pos : pos + len(g)] = codes
        doc[pos : pos + len(g) + 1] = i
        pos += len(g) + 1
    return sym, doc


def genome_of(sequence: np.ndarray, both_strands: bool) -> np.ndarray:
    """Genome index of each sequence index (two sequences per genome when
    both strands are indexed)."""
    return sequence >> 1 if both_strands else sequence


def collection_text(sym: np.ndarray, doc: np.ndarray, sentinel: bool) -> tuple[np.ndarray, int]:
    """The collection as integers in the narrowest type that fits: 1..d =
    terminator of sequence 0..d-1, then A, C, G, T; with sentinel, a final 0.
    Returns (text, alphabet size)."""
    n = len(sym)
    d = int(doc.max()) + 1
    dtype = np.uint8 if d + 5 <= 256 else np.uint16 if d + 5 <= 65536 else np.int32
    text = np.empty(n + int(sentinel), dtype=dtype)
    text[:n] = sym
    text[:n] += dtype(d)
    ends = np.flatnonzero(sym == 0)
    text[ends] = doc[ends].astype(dtype) + dtype(1)
    if sentinel:
        text[n] = 0
    return text, d + 5


def bwt_from_suffix_array(sym: np.ndarray, doc: np.ndarray, sa: np.ndarray, both_strands: bool):
    """(bwt, doc in BWT order) from an int32 suffix array, which is used up."""
    bwt_doc = genome_of(doc[sa], both_strands)
    sa -= 1  # in place; the row whose suffix starts the text wraps to the last terminator
    return sym[sa], bwt_doc


def count_runs(bwt: np.ndarray) -> int:
    """Number of maximal runs of equal characters."""
    return int(len(bwt) > 0) + int(np.count_nonzero(bwt[1:] != bwt[:-1]))


def bwt_string(bwt: np.ndarray) -> str:
    return "".join(SYMBOLS[c] for c in bwt.tolist())
