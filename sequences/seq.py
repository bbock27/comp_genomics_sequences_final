"""FASTA reading and writing and reverse complement (through Biopython),
deterministic seeding, and small sequence helpers."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Iterable

from Bio.Seq import Seq, reverse_complement
from Bio.SeqIO.FastaIO import FastaWriter, SimpleFastaParser
from Bio.SeqRecord import SeqRecord

ALPHABET = "ACGT"


def derive_seed(*parts: object) -> int:
    """Derive a 64-bit seed from a base seed and any number of labels.

    Every random stream gets its own seed this way, so that
    (for example) genome 3 at divergence 0.001 is the same sequence no matter
    how many other genomes are generated alongside it.
    """
    text = "/".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def rng_for(*parts: object) -> random.Random:
    return random.Random(derive_seed(*parts))


def random_sequence(rng: random.Random, length: int) -> str:
    return "".join(rng.choices(ALPHABET, k=length))


def random_genomes(length: int, copies: int, seed: int) -> list[str]:
    """Unrelated uniformly random genomes: the control that shares nothing."""
    return [random_sequence(rng_for(seed, "control", i), length) for i in range(copies)]


def revcomp(seq: str) -> str:
    return reverse_complement(seq)


def clean(seq: str) -> tuple[str, int]:
    """Uppercase and drop every character outside ACGT.

    Returns the cleaned sequence and the number of characters dropped.
    """
    upper = seq.upper()
    if set(upper) <= set(ALPHABET):
        return upper, 0
    kept = "".join(c for c in upper if c in ALPHABET)
    return kept, len(upper) - len(kept)


def read_fasta(path: str | Path) -> list[tuple[str, str]]:
    """Read a FASTA file into a list of (header without '>', sequence)."""
    with open(path) as fh:
        first = fh.read(1)
        if first not in ("", ">"):
            raise ValueError(f"{path}: sequence data before first header")
        fh.seek(0)
        return list(SimpleFastaParser(fh))


def _title(record: SeqRecord) -> str:
    return record.id


def write_fasta(path: str | Path, records: Iterable[tuple[str, str]], width: int = 80) -> None:
    """Write (header, sequence) records. width=0 puts each sequence on one line."""
    with open(path, "w") as fh:
        writer = FastaWriter(fh, wrap=width if width > 0 else None, record2title=_title)
        for header, seq in records:
            writer.write_record(SeqRecord(Seq(seq), id=header, description=""))


def sha256_of(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()
