"""FASTA reading and writing and reverse complement (through Biopython),
deterministic seeding, small sequence helpers, and DNA as small integers.

The last part is the only place that maps A, C, G, T to numbers:

codes     A, C, G, T -> 0, 1, 2, 3 and anything else -> 4. Two bits per base,
          used for packed k-mers (packed_kmers).
symbols   A, C, G, T -> 1, 2, 3, 4 and anything else -> 0. The alphabet of the
          BWT, where 0 is a sequence terminator.
"""

import hashlib
import random

import numpy as np
from Bio.Seq import Seq, reverse_complement
from Bio.SeqIO.FastaIO import FastaWriter, SimpleFastaParser
from Bio.SeqRecord import SeqRecord

ALPHABET = "ACGT"


def derive_seed(*parts):
    """A 64-bit seed from a base seed and any number of labels, so each random stream gets its own."""
    text = "/".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def rng_for(*parts):
    return random.Random(derive_seed(*parts))


def random_sequence(rng, length):
    return "".join(rng.choices(ALPHABET, k=length))


def random_genomes(length, copies, seed):
    """Unrelated uniformly random genomes, used as a control that shares nothing."""
    return [random_sequence(rng_for(seed, "control", i), length) for i in range(copies)]


def revcomp(seq):
    return reverse_complement(seq)


def clean(seq):
    """Uppercase and drop every character outside ACGT. Returns the cleaned
    sequence and the number of characters dropped."""
    upper = seq.upper()
    if set(upper) <= set(ALPHABET):
        return upper, 0
    kept = "".join(c for c in upper if c in ALPHABET)
    return kept, len(upper) - len(kept)


def read_fasta(path):
    """Read a FASTA file into a list of (header without '>', sequence)."""
    with open(path) as fh:
        first = fh.read(1)
        if first not in ("", ">"):
            raise ValueError(f"{path}: sequence data before first header")
        fh.seek(0)
        return list(SimpleFastaParser(fh))


def _title(record):
    return record.id


def write_fasta(path, records, width=80):
    """Write (header, sequence) records. width=0 puts each sequence on one line."""
    with open(path, "w") as fh:
        writer = FastaWriter(fh, wrap=width if width > 0 else None, record2title=_title)
        for header, seq in records:
            writer.write_record(SeqRecord(Seq(seq), id=header, description=""))


def sha256_of(text):
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------- DNA as small integers

BASES = "ACGT"
INVALID = 4  # the code of a character that is not a base

_CODES = np.full(256, INVALID, dtype=np.uint8)
_SYMBOLS = np.zeros(256, dtype=np.uint8)
for _i, _c in enumerate(BASES):
    _CODES[ord(_c)] = _i
    _SYMBOLS[ord(_c)] = _i + 1


def _bytes(sequence):
    return np.frombuffer(sequence.encode("ascii", "replace"), dtype=np.uint8)


def codes(sequence):
    """One uint8 per character: 0..3 for A, C, G, T and 4 for anything else."""
    return _CODES[_bytes(sequence)]


def symbols(sequence):
    """One uint8 per character: 1..4 for A, C, G, T and 0 for anything else."""
    return _SYMBOLS[_bytes(sequence)]


def joined(reads, encode):
    """All reads encoded end to end in one array (encode is codes or symbols),
    plus offsets. Read i is at [offsets[i], offsets[i + 1])."""
    offsets = np.zeros(len(reads) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(r) for r in reads])
    return encode("".join(reads)), offsets


def packed_kmers(sequence, k):
    """The k-mer starting at every position of an ACGT string, two bits per
    base in one uint64 each (k at most 32)."""
    n = len(sequence) - k + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    bases = codes(sequence).astype(np.uint64)
    out = np.zeros(n, dtype=np.uint64)
    for j in range(k):
        out = (out << np.uint64(2)) | bases[j : j + n]
    return out
