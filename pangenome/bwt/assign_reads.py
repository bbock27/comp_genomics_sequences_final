"""Assign reads to genomes by backward search on the collection BWT.

For every read, report the set of genomes it most likely came from: the
genomes that contain it exactly, or, for a read with sequencing errors, the
genomes that share the most bases with it in exactly matching pieces (see
pangenome.bwt.index.search for the search and the voting).

The index holds every genome and its reverse complement, so a read is found
whichever strand it was sequenced from.

Input reads are a FASTA file. If a .tsv with the same name sits next to it,
the assignment is scored against it (see pangenome.scoring.score_reads).

Usage:
    python -m pangenome.bwt.assign_reads --collection data/alf/d0.01 --num-genomes 4
    python -m pangenome.bwt.assign_reads --collection data/alf/d0.01 --reads my_reads.fasta

The index is any step of pangenome.bwt.index (--step, default the baseline);
they differ in time and memory, not in what they assign. With --step stored
and --index FILE.npz the index is built once and loaded on later runs.

Without --reads, both read sets sampled for that collection size are used
(<collection>/nNNN/reads_err0.fasta and reads_err0.01.fasta).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from sequences.collection import genome_name, output_dir, read_genomes
from sequences.seq import read_fasta

from ..scoring import default_read_files, report_reads
from .index import STEPS, FMIndex, index_class

RESULTS = "results/bwt_read_assignment"


def write_assignments(path: Path, ids: list[str], reads: list[str], assigned: list[list[int]], votes: np.ndarray,
                      matched: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.write("read_id\tlength\tmatched_bases\tbest_votes\tnum_genomes\tassigned\n")
        for i, read_id in enumerate(ids):
            names = ",".join(genome_name(g) for g in assigned[i]) or "-"
            best = int(votes[i].max()) if assigned[i] else 0
            fh.write(f"{read_id}\t{len(reads[i])}\t{int(matched[i])}\t{best}\t{len(assigned[i])}\t{names}\n")


def assign_file(index: FMIndex, path: Path, out: Path, min_length: int) -> dict | None:
    """Assign the reads of one FASTA file, write <out>/<name>.tsv, and return
    the score against the truth beside the reads (None without truth)."""
    records = read_fasta(path)
    ids = [header.split()[0] for header, _ in records]
    reads = [seq.upper() for _, seq in records]
    start = time.perf_counter()
    votes, matched = index.votes(reads, min_length)
    best = votes.max(axis=1, initial=0)
    assigned = [np.nonzero(row == top)[0].tolist() if top > 0 else [] for row, top in zip(votes, best)]
    elapsed = time.perf_counter() - start
    target = out / f"{path.stem}.tsv"
    write_assignments(target, ids, reads, assigned, votes, matched)
    whole = int(sum(m == len(r) for m, r in zip(matched, reads)))
    print(f"{path}: {len(reads)} reads in {elapsed:.2f} s; {whole} match end to end, "
          f"{sum(1 for a in assigned if not a)} unassigned -> {target}", file=sys.stderr)
    return report_reads(path, ids, assigned, index.num_genomes)


def make_index(step: str, index_file: str | None, genomes: list[str], both_strands: bool) -> tuple[FMIndex, str]:
    """The index of one step of pangenome.bwt.index, and "built" or "loaded".

    With index_file the index is loaded from it if the file exists, and built
    and saved there otherwise; that needs a step that can save its index.
    """
    cls = index_class(step)
    if index_file is None:
        return cls.build(genomes, both_strands), "built"
    if not hasattr(cls, "load"):
        raise SystemExit(f"step {step} cannot save or load its index; use --step stored or later")
    if Path(index_file).exists():
        index = cls.load(index_file)
        if index.num_genomes != len(genomes) or index.both_strands != both_strands:
            raise SystemExit(f"{index_file} holds {index.num_genomes} genomes, "
                             f"{'both strands' if index.both_strands else 'forward strand only'}: not what was "
                             "asked for")
        return index, "loaded"
    index = cls.build(genomes, both_strands)
    index.save(index_file)
    return index, "built and saved"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pangenome.bwt.assign_reads", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collection", required=True,
                        help="collection directory: one with genomes.fasta, or an ALF run")
    parser.add_argument("--num-genomes", type=int, help="use only the first N genomes")
    parser.add_argument("--reads", nargs="+", help="FASTA files of reads (default: the collection's sampled reads)")
    parser.add_argument("--min-length", type=int, default=20,
                        help="shortest matching piece of a read that votes (default 20)")
    parser.add_argument("--forward-only", action="store_true",
                        help="index forward strands only; minus-strand reads are then not found")
    parser.add_argument("--step", choices=list(STEPS), default="baseline",
                        help="which step of pangenome.bwt.index to use as the index (default baseline); all give "
                             "the same assignments")
    parser.add_argument("--index", help="index file ending in .npz: loaded if it exists, otherwise built and saved "
                                        "there (needs --step stored or later)")
    parser.add_argument("--out", help=f"output directory (default {RESULTS}/<collection>_nNNN)")
    args = parser.parse_args(argv)

    genomes = read_genomes(args.collection, args.num_genomes)
    files = [Path(p) for p in args.reads] if args.reads else default_read_files(args.collection, len(genomes))
    if not files:
        raise SystemExit(f"no reads found for {len(genomes)} genomes of {args.collection}; pass --reads, or sample "
                         "them first (python -m alfsim samples, python -m realdata samples)")
    out = output_dir(args.out, RESULTS, args.collection, len(genomes))

    start = time.perf_counter()
    index, how = make_index(args.step, args.index, genomes, not args.forward_only)
    strands = "both strands" if index.both_strands else "forward strand only"
    print(f"{len(genomes)} genomes, {int(index.first[-1])} characters ({strands}), index ({args.step}) {how} in "
          f"{time.perf_counter() - start:.1f} s", file=sys.stderr)
    for path in files:
        assign_file(index, path, out, args.min_length)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
