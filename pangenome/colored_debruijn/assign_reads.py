"""Assign reads to genomes with the colored de Bruijn graph.

For every read, report the set of genomes it most likely came from. Each
k-mer of the read is looked up in the graph, and every genome that contains
the k-mer gets one vote. The read is assigned to every genome that ties for
the most votes.

A read without errors has all its k-mers in each genome that contains it, so
those genomes tie with one vote per k-mer. A wrong base spoils the k-mers
that cover it (up to k of them); the others still vote.

Unlike the BWT search (pangenome.bwt.assign_reads), the graph does not check
that the k-mers sit next to each other in a genome: a genome that holds every
k-mer of a read in different places gets the same votes as one that holds
the read. A read shorter than k has no k-mer and is not assigned.

Input reads are a FASTA file. If a .tsv with the same name sits next to it,
the assignment is scored against it (see pangenome.scoring.score_reads).

Usage:
    python -m pangenome.colored_debruijn.assign_reads --collection data/alf/d0.01 --num-genomes 4 --step packed
    python -m pangenome.colored_debruijn.assign_reads --collection data/alf_small/d0.01 --reads my_reads.fasta

The table of k-mers is any step of this package (--step, default dict); the
steps differ in time and memory, not in what they assign.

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
from . import DEFAULT_K, STEPS, table_class

RESULTS = "results/debruijn_read_assignment"


def assign(table, reads: list[str]) -> tuple[list[list[int]], np.ndarray, np.ndarray]:
    """(assigned, votes, found). assigned[i] is the genomes that tie for the
    most votes of read i ([] if none of its k-mers is in the graph)."""
    votes, found = table.votes(reads)
    best = votes.max(axis=1, initial=0)
    assigned = [np.nonzero(row == top)[0].tolist() if top > 0 else [] for row, top in zip(votes, best)]
    return assigned, votes, found


def write_assignments(path: Path, ids: list[str], reads: list[str], k: int, assigned: list[list[int]],
                      votes: np.ndarray, found: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.write("read_id\tlength\tkmers\tkmers_found\tbest_votes\tnum_genomes\tassigned\n")
        for i, read_id in enumerate(ids):
            names = ",".join(genome_name(g) for g in assigned[i]) or "-"
            best = int(votes[i].max()) if assigned[i] else 0
            fh.write(f"{read_id}\t{len(reads[i])}\t{max(len(reads[i]) - k + 1, 0)}\t{int(found[i])}\t{best}\t"
                     f"{len(assigned[i])}\t{names}\n")


def assign_file(table, path: Path, out: Path) -> dict | None:
    """Assign the reads of one FASTA file, write <out>/<name>.tsv, and return
    the score against the truth beside the reads (None without truth)."""
    records = read_fasta(path)
    ids = [header.split()[0] for header, _ in records]
    reads = [seq.upper() for _, seq in records]
    start = time.perf_counter()
    assigned, votes, found = assign(table, reads)
    elapsed = time.perf_counter() - start
    target = out / f"{path.stem}.tsv"
    write_assignments(target, ids, reads, table.k, assigned, votes, found)
    whole = int(sum(f == len(r) - table.k + 1 and f > 0 for f, r in zip(found, reads)))
    print(f"{path}: {len(reads)} reads in {elapsed:.2f} s; {whole} with every k-mer in the graph, "
          f"{sum(1 for a in assigned if not a)} unassigned -> {target}", file=sys.stderr)
    return report_reads(path, ids, assigned, table.num_genomes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pangenome.colored_debruijn.assign_reads", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collection", required=True,
                        help="collection directory: one with genomes.fasta, or an ALF run")
    parser.add_argument("--num-genomes", type=int, help="use only the first N genomes")
    parser.add_argument("--reads", nargs="+", help="FASTA files of reads (default: the collection's sampled reads)")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help=f"k-mer length (default {DEFAULT_K})")
    parser.add_argument("--step", choices=list(STEPS), default="dict",
                        help="how the k-mers and their colors are stored (default dict); all give the same "
                             "assignments")
    parser.add_argument("--forward-only", action="store_true",
                        help="k-mers of the forward strands only; minus-strand reads are then not found")
    parser.add_argument("--out", help=f"output directory (default {RESULTS}/<collection>_nNNN_kKK)")
    args = parser.parse_args(argv)

    genomes = read_genomes(args.collection, args.num_genomes)
    files = [Path(p) for p in args.reads] if args.reads else default_read_files(args.collection, len(genomes))
    if not files:
        raise SystemExit(f"no reads found for {len(genomes)} genomes of {args.collection}; pass --reads, or sample "
                         "them first (python -m alfsim samples, python -m realdata samples)")
    default = output_dir(None, RESULTS, args.collection, len(genomes))
    out = Path(args.out) if args.out else default.with_name(f"{default.name}_k{args.k}")

    start = time.perf_counter()
    table = table_class(args.step).build(genomes, args.k, not args.forward_only)
    strands = "both strands" if table.both_strands else "forward strand only"
    print(f"{len(genomes)} genomes, k = {args.k} ({strands}): {len(table)} k-mers, table ({args.step}) built in "
          f"{time.perf_counter() - start:.1f} s", file=sys.stderr)
    for path in files:
        assign_file(table, path, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
