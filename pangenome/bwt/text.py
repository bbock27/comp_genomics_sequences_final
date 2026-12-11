"""The collection text: how genomes become the string that is indexed.

Every builder (pangenome.bwt.construction) starts from the text defined here,
an EncodedText, and returns the two arrays described at the end, a Bwt.

The collection is the concatenation  G0 $0 G1 $1 ... , where every genome has
its own terminator and terminators sort before all bases, in genome order.
Because each terminator is unique, comparing two suffixes never reads past the
first terminator, so a suffix is ordered by the rest of its own genome only.

The similarity analysis relies on what follows from that: the suffix order of
any sub-collection is the full order with the other genomes' rows removed.

A genome and its reverse complement are the same molecule, but as strings
they share nothing. An index of forward strands alone therefore treats a
genome read off the other strand, an inverted segment, or a read from the
minus strand as unrelated sequence. With both_strands=True every genome is
followed by its reverse complement as a sequence of its own, with its own
terminator (genome i becomes sequences 2i and 2i+1, as in ropebwt3). The
document array names the genome whichever strand the row is on, so the
sub-collection property still holds for genomes.

Every builder returns these two arrays. The suffix array is only an
intermediate and is not kept.

bwt   uint8 per row: 0 for '$', 1-4 for A, C, G, T. The character before
      each suffix; a suffix at the start of a genome gets '$'.
doc   the genome each row's suffix starts in (the document array)
"""

from dataclasses import dataclass

import numpy as np

from ..data.seq import revcomp, symbols

SYMBOLS = "$ACGT"
LIMIT = 2**31 - 1  # longest text, with a sentinel, that 32-bit positions can hold


def with_reverse_strands(genomes):
    """Every genome followed by its reverse complement."""
    sequences = []
    for g in genomes:
        sequences.append(g)
        sequences.append(revcomp(g))
    return sequences


def encode(genomes, both_strands=False):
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
        codes = symbols(g)
        if not codes.all():
            raise ValueError(f"genome {i} contains characters outside ACGT")
        sym[pos : pos + len(g)] = codes
        doc[pos : pos + len(g) + 1] = i
        pos += len(g) + 1
    return sym, doc


def genome_of(sequence, both_strands):
    """Genome index of each sequence index (two sequences per genome when
    both strands are indexed)."""
    return sequence >> 1 if both_strands else sequence


@dataclass(frozen=True)
class EncodedText:
    """The collection text, encoded once and handed to whatever needs it.

    sym           the symbol of every text position (0 = terminator, 1-4 = ACGT)
    sequence      the sequence index of every text position
    num_genomes   genomes in the collection
    both_strands  whether every genome is followed by its reverse complement
                  (then sequence s belongs to genome s // 2)
    """

    sym: np.ndarray
    sequence: np.ndarray
    num_genomes: int
    both_strands: bool

    @classmethod
    def from_genomes(cls, genomes, both_strands=True):
        sym, sequence = encode(genomes, both_strands)
        return cls(sym, sequence, len(genomes), both_strands)

    def subset(self, genomes):
        """The text of only these genomes, in the order given. Same result as
        from_genomes on those genomes, without encoding the strings again."""
        per_genome = 2 if self.both_strands else 1
        ends = np.flatnonzero(self.sym == 0) + 1  # one past each terminator
        starts = np.concatenate([[0], ends[:-1]])
        count = len(genomes) * per_genome
        pieces, labels = [], []
        for i, g in enumerate(genomes):
            for strand in range(per_genome):
                s = g * per_genome + strand
                pieces.append(self.sym[starts[s]:ends[s]])
                labels.append(np.full(ends[s] - starts[s], i * per_genome + strand,
                                      dtype=np.uint8 if count <= 256 else np.uint16))
        return EncodedText(np.concatenate(pieces), np.concatenate(labels), len(genomes), self.both_strands)


@dataclass
class Bwt:
    """What every builder returns.

    bwt           uint8 per row: 0 for '$', 1-4 for A, C, G, T
    doc           the genome each row's suffix starts in (the document array)
    num_genomes   genomes in the collection
    both_strands  whether reverse complements were indexed
    """

    bwt: np.ndarray
    doc: np.ndarray
    num_genomes: int
    both_strands: bool

    @property
    def runs(self):
        return count_runs(self.bwt)


def bwt_from_suffix_array(text, sa):
    """The BWT and document array from a suffix array of the text. The suffix
    array is overwritten.

    The character before position 0 wraps around to the last terminator, and
    the character before any other sequence start is a terminator too, so
    both come out as '$'.
    """
    doc = genome_of(text.sequence[sa], text.both_strands)
    sa -= 1
    return Bwt(text.sym[sa], doc, text.num_genomes, text.both_strands)


def count_runs(bwt):
    """Number of maximal runs of equal characters."""
    return int(len(bwt) > 0) + int(np.count_nonzero(bwt[1:] != bwt[:-1]))

