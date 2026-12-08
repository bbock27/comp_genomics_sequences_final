"""Reads and query patterns sampled from a collection, with their ground truth.

Query patterns come in three classes:

present      an exact substring of one genome
mutated      a substring with a fixed number of substituted bases
random       uniformly random sequence

The class says how a pattern was *built*. Whether it actually occurs in some
genome (a mutated pattern can land on a repeat, for example) is recorded
separately in ``present_in``, computed by :mod:`sequences.truth`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

from .collection import genome_name
from .seq import ALPHABET, random_sequence, revcomp, rng_for, write_fasta
from .truth import exact_presence

CLASSES = ("present", "mutated", "random")


def pick_window(genomes: list[str], rng: random.Random, length: int) -> tuple[int, int]:
    """Pick (genome, offset) uniformly over all windows of the given length."""
    weights = [max(len(g) - length + 1, 0) for g in genomes]
    if not any(weights):
        raise ValueError(f"no genome is at least {length} bases long")
    g = rng.choices(range(len(genomes)), weights=weights)[0]
    return g, rng.randrange(weights[g])


def substitute(seq: str, rng: random.Random, rate: float) -> tuple[str, list[tuple[int, str, str]]]:
    """Substitute each base independently with probability ``rate``."""
    edits: list[tuple[int, str, str]] = []
    if rate <= 0:
        return seq, edits
    chars = list(seq)
    for i, c in enumerate(chars):
        if rng.random() < rate:
            new = rng.choice([b for b in ALPHABET if b != c])
            edits.append((i, c, new))
            chars[i] = new
    return "".join(chars), edits


@dataclass
class Read:
    """A read and its ground truth.

    genome, offset  source genome index and 0-based start in that genome
                    (always on the forward strand of the genome)
    strand          '+' or '-'; a '-' read is the reverse complement of
                    genome[offset : offset + length]
    errors          number of substituted bases
    ref_offset      reference coordinate of the read's start, -1 when the
                    collection has none (only old-simulator collections do)
    present_in      genomes containing the read exactly (filled in by truth)
    source_in       genomes containing the read's error-free original. Every
                    one of them is an equally correct answer to "which genome
                    is this read from". Equal to present_in when errors == 0.
    source_seq      the error-free window on the genome's forward strand (kept
                    in memory only when the read has errors; not written)
    """

    id: str
    seq: str
    genome: int
    offset: int
    strand: str = "+"
    errors: int = 0
    ref_offset: int = -1
    present_in: list[int] | None = field(default=None)
    source_in: list[int] | None = field(default=None)
    source_seq: str | None = field(default=None, repr=False)


def sample_reads(
    genomes: list[str],
    rng: random.Random,
    num: int,
    length: int,
    error_rate: float = 0.0,
    both_strands: bool = False,
    to_reference: list | None = None,
) -> list[Read]:
    """Sample reads uniformly over the genomes. to_reference, when given, has
    one object per genome whose copy_to_ref(offset) is the reference coordinate."""
    width = max(6, len(str(num)))
    reads = []
    for i in range(num):
        g, offset = pick_window(genomes, rng, length)
        seq = window = genomes[g][offset : offset + length]
        strand = "+"
        if both_strands and rng.random() < 0.5:
            seq, strand = revcomp(seq), "-"
        seq, edits = substitute(seq, rng, error_rate)
        ref_offset = to_reference[g].copy_to_ref(offset) if to_reference else -1
        reads.append(Read(f"r{i:0{width}d}", seq, g, offset, strand, len(edits), ref_offset,
                          source_seq=window if edits else None))
    return reads


def _present(present_in: list[int] | None) -> str:
    return ",".join(genome_name(g) for g in present_in) if present_in else "-"


def write_reads(prefix: str | Path, reads: list[Read]) -> None:
    """Write <prefix>.fasta (sequences) and <prefix>.tsv (ground truth)."""
    prefix = str(prefix)
    write_fasta(
        prefix + ".fasta",
        ((f"{r.id} genome={genome_name(r.genome)} offset={r.offset} strand={r.strand} errors={r.errors}", r.seq) for r in reads),
        width=0,
    )
    with_truth = any(r.present_in is not None for r in reads)
    with open(prefix + ".tsv", "w") as fh:
        cols = ["read_id", "genome", "offset", "strand", "length", "errors", "ref_offset"]
        fh.write("\t".join(cols + (["present_in", "source_in"] if with_truth else [])) + "\n")
        for r in reads:
            row = [r.id, genome_name(r.genome), r.offset, r.strand, len(r.seq), r.errors, r.ref_offset]
            if with_truth:
                row += [_present(r.present_in), _present(r.source_in)]
            fh.write("\t".join(map(str, row)) + "\n")


@dataclass
class Query:
    """A query pattern and how it was built.

    genome, offset    source window (present, mutated) or the left part's
                      genome and start (recombinant); -1 for random
    genome2, offset2  recombinant only: the right part's genome and its start
    breakpoint        recombinant only: length of the left part, so
                      seq[:breakpoint] is from genome and the rest from genome2
    variant_gap       recombinant only: number of reference bases between the
                      two switched variants (the bases both genomes share)
    edits             mutated only: "pos:old>new" for each substitution
    """

    id: str
    cls: str
    seq: str
    genome: int = -1
    offset: int = -1
    genome2: int = -1
    offset2: int = -1
    breakpoint: int = -1
    variant_gap: int = -1
    edits: str = "-"
    present_in: list[int] | None = field(default=None)


def make_queries(
    genomes: list[str],
    rng: random.Random,
    num_per_class: int,
    length: int,
    mutations: int = 1,
    classes: tuple[str, ...] = CLASSES,
) -> list[Query]:
    """Build ``num_per_class`` queries of each class."""
    queries: list[Query] = []

    def qid() -> str:
        return f"q{len(queries):06d}"

    if "present" in classes:
        for _ in range(num_per_class):
            g, off = pick_window(genomes, rng, length)
            queries.append(Query(qid(), "present", genomes[g][off : off + length], g, off))

    if "mutated" in classes:
        for _ in range(num_per_class):
            g, off = pick_window(genomes, rng, length)
            chars = list(genomes[g][off : off + length])
            edits = []
            for p in sorted(rng.sample(range(length), min(mutations, length))):
                new = rng.choice([b for b in ALPHABET if b != chars[p]])
                edits.append(f"{p}:{chars[p]}>{new}")
                chars[p] = new
            queries.append(Query(qid(), "mutated", "".join(chars), g, off, edits=";".join(edits) or "-"))

    if "random" in classes:
        for _ in range(num_per_class):
            queries.append(Query(qid(), "random", random_sequence(rng, length)))

    return queries


def write_queries(prefix: str | Path, queries: list[Query]) -> None:
    """Write <prefix>.fasta (sequences) and <prefix>.tsv (ground truth)."""
    prefix = str(prefix)
    write_fasta(prefix + ".fasta", ((f"{q.id} class={q.cls}", q.seq) for q in queries), width=0)
    with_truth = any(q.present_in is not None for q in queries)

    def name(g: int) -> str:
        return genome_name(g) if g >= 0 else "-"

    def num(x: int) -> str:
        return str(x) if x >= 0 else "-"

    with open(prefix + ".tsv", "w") as fh:
        cols = ["query_id", "class", "length", "genome", "offset", "genome2", "offset2", "breakpoint", "variant_gap", "edits"]
        fh.write("\t".join(cols + (["present_in"] if with_truth else [])) + "\n")
        for q in queries:
            row = [q.id, q.cls, str(len(q.seq)), name(q.genome), num(q.offset), name(q.genome2), num(q.offset2),
                   num(q.breakpoint), num(q.variant_gap), q.edits]
            if with_truth:
                row.append(_present(q.present_in))
            fh.write("\t".join(row) + "\n")


def add_truth(items, genomes: list[str]) -> None:
    """Fill in present_in for reads or queries (reads on '-' are flipped back),
    and source_in for reads (genomes containing the error-free original)."""
    patterns = [revcomp(x.seq) if getattr(x, "strand", "+") == "-" else x.seq for x in items]
    with_errors = [x for x in items if getattr(x, "source_seq", None)]
    found = exact_presence(patterns + [x.source_seq for x in with_errors], genomes)
    for x, f in zip(items, found):
        x.present_in = f
        if hasattr(x, "source_in"):
            x.source_in = f
    for x, f in zip(with_errors, found[len(items):]):
        x.source_in = f


def samples_for(genomes: list[str], label: str, sizes: list[int], args, read_sampler=sample_reads,
                query_maker=make_queries):
    """Reads and queries for every collection size, with truth from one pass.

    args carries the sampling options (seed, num_reads, read_length,
    read_error_rates, both_strands, num_queries, query_length, mutations,
    no_truth). Returns (size, file prefix, items, writer) for every file.
    """
    batches = []  # (n, file prefix, items, writer)
    for n in sizes:
        first = genomes[:n]
        for err in args.read_error_rates:
            rng = rng_for(args.seed, "reads", label, n, args.read_length, err)
            reads = read_sampler(first, rng, args.num_reads, args.read_length, err, args.both_strands)
            batches.append((n, f"reads_err{err:g}", reads, write_reads))
        rng = rng_for(args.seed, "queries", label, n, args.query_length)
        queries = query_maker(first, rng, args.num_queries, args.query_length, args.mutations)
        batches.append((n, "queries", queries, write_queries))
    if not args.no_truth:
        everything = [x for _, _, items, _ in batches for x in items]
        add_truth(everything, genomes)  # one scan of every genome
        for n, _, items, _ in batches:
            for x in items:
                x.present_in = [g for g in x.present_in if g < n]
                if getattr(x, "source_in", None) is not None:
                    x.source_in = [g for g in x.source_in if g < n]
    return batches
