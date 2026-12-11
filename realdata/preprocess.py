"""Turn a downloaded assembly into one clean, consistently oriented chromosome.

Three steps, each recorded in the output table:

1. Chromosome only. A complete assembly holds the chromosome plus any
   plasmids as separate FASTA records; we keep the longest record.
2. No ambiguous bases. Characters outside ACGT are removed.
3. Same strand and start. Circular chromosomes are deposited starting anywhere
   and on either strand. We locate the dnaA gene (which sits next to the
   origin of replication) using k-mers of the E. coli K-12 dnaA sequence,
   reverse-complement the chromosome if dnaA is on the reverse strand, and
   rotate it to begin at the first base of dnaA.
"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pangenome.data.seq import packed_kmers
from pangenome.data.seq import clean, read_fasta, revcomp

ANCHOR_FILE = Path(__file__).with_name("dnaA_k12.fasta")
K = 31

def load_anchor():
    return read_fasta(ANCHOR_FILE)[0][1]


def _anchor_start(genome_kmers, anchor, genome_length):
    """Where a copy of ``anchor`` starts in the genome, by k-mer voting.

    Each anchor k-mer found in the genome votes for (its position - its offset
    in the anchor). Indels inside the gene shift the votes of everything after
    them, so the start is taken from the agreeing k-mer nearest the start of
    the anchor. Returns (start modulo genome length, number of agreeing k-mers),
    or (-1, 0) if no anchor k-mer is in the genome.
    """
    akm = packed_kmers(anchor, K)
    values, first = np.unique(akm, return_index=True)  # ignore k-mers repeated within the anchor
    hits = np.nonzero(np.isin(genome_kmers, values))[0]
    if len(hits) == 0:
        return -1, 0
    offsets = first[np.searchsorted(values, genome_kmers[hits])]
    starts = (hits - offsets) % genome_length
    mode, count = Counter(starts.tolist()).most_common(1)[0]
    # hits within 60 bases of the most common start belong to the same gene copy
    delta = (starts - mode + genome_length // 2) % genome_length - genome_length // 2
    near = np.abs(delta) <= 60
    best = np.argmin(np.where(near, offsets, len(anchor)))
    return int(starts[best]), int(near.sum())


@dataclass
class Normalized:
    seq: str
    strand: str  # '+' kept as deposited, '-' reverse-complemented
    rotation: int  # bases moved from the front to the back (after any flip)
    anchor_votes: int  # anchor k-mers agreeing on the start (0 = anchor not found)


def normalize(seq, anchor):
    """Reverse-complement and rotate a circular chromosome to start at the anchor."""
    n = len(seq)
    kmers = packed_kmers(seq, K)
    fwd_start, fwd_votes = _anchor_start(kmers, anchor, n)
    rc_votes = _anchor_start(kmers, revcomp(anchor), n)[1]
    if max(fwd_votes, rc_votes) == 0:
        return Normalized(seq, "+", 0, 0)
    if fwd_votes >= rc_votes:
        strand, start, votes = "+", fwd_start, fwd_votes
    else:
        # flip the genome, then find the start again on the forward strand
        seq, strand = revcomp(seq), "-"
        start, votes = _anchor_start(packed_kmers(seq, K), anchor, n)
    return Normalized(seq[start:] + seq[:start], strand, start, votes)


@dataclass
class Processed:
    seq: str
    records: int  # records in the assembly (chromosome + plasmids)
    other_bases: int  # bases in the records dropped
    ambiguous: int  # non-ACGT characters removed
    strand: str
    rotation: int
    anchor_votes: int


def process_assembly(fasta, anchor):
    records = read_fasta(fasta)
    if not records:
        raise ValueError(f"{fasta}: no FASTA records")
    raw = records[0][1]
    for _, candidate in records[1:]:  # keep the longest record (the first one on a tie)
        if len(candidate) > len(raw):
            raw = candidate
    seq, dropped = clean(raw)
    norm = normalize(seq, anchor)
    return Processed(norm.seq, len(records), sum(len(s) for _, s in records) - len(raw), dropped,
                     norm.strand, norm.rotation, norm.anchor_votes)
