"""The command line of the similarity methods: python -m pangenome.bwt.similarity"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

from sequences.collection import output_dir, read_genomes

from ...scoring import report_agreement
from ..construction import BUILDERS
from .measures import write_results
from .naive import similarity_naive
from .naive_parallel import similarity_naive_parallel
from .parallel import similarity_parallel
from .sweep import similarity

METHODS = {
    "sweep": "one BWT of the collection, one pass over its rows",
    "parallel": "the same pass spread over several cores",
    "naive": "a separate BWT for every pair of genomes",
    "naive_parallel": "those BWTs built in several processes",
}
RESULTS = "results/bwt_similarity"


def print_summary(res: dict, genomes: list[str], elapsed: float, collection: str, out: Path) -> None:
    """Report timing, the range of both measures, and agreement with the
    true distances when the collection has them (see load_truth)."""
    d = len(genomes)
    iu = np.triu_indices(d, 1)
    total = int(np.diag(res["n"]).sum())
    strands = "both strands" if res.get("both_strands") else "forward strand only"
    print(f"{d} genomes, {total} characters ({strands}), built and compared in {elapsed:.1f} s", file=sys.stderr)
    if "build_seconds" in res:
        print(f"  building the BWT {res['build_seconds']:.2f} s, sweep {res['sweep_seconds']:.2f} s", file=sys.stderr)
    if "collection_runs" in res:
        print(f"whole collection: r = {res['collection_runs']}, r/n = {res['collection_runs'] / res['collection_n']:.5f}",
              file=sys.stderr)
    print(f"pairs: r/n from {res['r_over_n'][iu].min():.5f} to {res['r_over_n'][iu].max():.5f}; "
          f"distance from {res['distance'][iu].min():.4f} to {res['distance'][iu].max():.4f}", file=sys.stderr)
    report_agreement({"r_over_n": res["r_over_n"], "distance": res["distance"]}, collection)
    print(f"wrote {out}/pairs.tsv, r_over_n_matrix.tsv, distance_matrix.tsv", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    methods = "\n".join(f"  {name:15s} {what}" for name, what in METHODS.items())
    parser = argparse.ArgumentParser(prog="python -m pangenome.bwt.similarity",
                                     description=f"{sys.modules[__package__].__doc__}\nMethods:\n{methods}",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collection", required=True,
                        help="collection directory: one with genomes.fasta, or an ALF run")
    parser.add_argument("--num-genomes", type=int, help="use only the first N genomes")
    parser.add_argument("--method", choices=list(METHODS), default="sweep",
                        help="how the run counts are computed (default sweep); the results do not depend on it")
    parser.add_argument("--builder", choices=list(BUILDERS), default="prefix_doubling",
                        help="how the BWT is constructed, any of pangenome.bwt.construction (default "
                             "prefix_doubling); the results do not depend on it")
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="cores for the parallel methods (default: all of them)")
    parser.add_argument("--forward-only", action="store_true",
                        help="index forward strands only (default: every genome with its reverse complement)")
    parser.add_argument("--out", help=f"output directory (default {RESULTS}[_METHOD]/<collection>_nNNN)")
    args = parser.parse_args(argv)

    genomes = read_genomes(args.collection, args.num_genomes)
    default_dir = RESULTS if args.method == "sweep" else f"{RESULTS}_{args.method}"
    out = output_dir(args.out, default_dir, args.collection, len(genomes))
    both = not args.forward_only

    start = time.time()
    if args.method == "sweep":
        res = similarity(genomes, both, args.builder)
    elif args.method == "parallel":
        res = similarity_parallel(genomes, args.workers, both, args.builder)
    elif args.method == "naive":
        res = similarity_naive(genomes, progress=True, both_strands=both, builder=args.builder)
    else:
        res = similarity_naive_parallel(genomes, args.workers, progress=True, both_strands=both, builder=args.builder)
    elapsed = time.time() - start

    write_results(out, res)
    print_summary(res, genomes, elapsed, args.collection, out)
    return 0
