"""Command-line interface of the OLD simulator: python -m archive.old_simulator <command> ...

Genome collections now come from ALF (python -m alfsim). This is kept runnable
as the record of the earlier experiments; reads and queries can also be sampled with
python -m alfsim samples and python -m realdata samples.

Commands
--------
fetch-reference  download E. coli K-12 MG1655 (NC_000913.3) from NCBI
genomes          mutate a reference into a collection with a variant log
control          unrelated random genomes (non-repetitive control)
reads            sample reads from a collection
queries          build query patterns from a collection
suite            everything above for a grid of sizes and divergences
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from sequences.collection import genome_name, load_collection
from sequences.reference import DEFAULT_REFERENCE, ECOLI_ACCESSION, fetch_reference, load_reference
from sequences.sampling import add_truth, samples_for
from sequences.seq import random_genomes, rng_for, sha256_of, write_fasta

from . import __version__
from .genomes import (
    MutationModel, load_variant_logs, newick, pairwise_truth, simulate_collection, simulate_tree_collection,
    write_pairwise, write_variants,
)
from .queries import make_queries, write_queries
from .reads import sample_reads, write_reads


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def model_from(args: argparse.Namespace) -> MutationModel:
    return MutationModel(args.snp_frac, args.ins_frac, args.del_frac, args.max_indel)


def write_collection(out: Path, genomes: list[str], logs, manifest: dict, label: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_fasta(out / "genomes.fasta", ((f"{genome_name(i)} {label}", g) for i, g in enumerate(genomes)))
    if logs is not None:
        write_variants(out / "variants.tsv", logs)
        counts = Counter(v.kind for vs in logs for v in vs)
        manifest["variants"] = {"total": sum(counts.values()), **dict(sorted(counts.items()))}
    manifest["simulator_version"] = __version__
    manifest["genome_lengths"] = [len(g) for g in genomes]
    manifest["note"] = "Genome i depends only on (seed, divergence, i): the first n records are the n-genome collection."
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def make_genomes(header: str, ref: str, copies: int, divergence: float, seed: int, model: MutationModel,
                 out: Path, tree_height: int | None = None, variation: float = 0.0) -> None:
    """Write a mutated collection: star model, or tree model if tree_height is set."""
    if tree_height:
        genomes, logs = simulate_tree_collection(ref, copies, divergence, seed, model, tree_height, variation)
        relation = {"relation": "tree", "tree_height": tree_height, "branch_variation": variation}
    else:
        genomes, logs = simulate_collection(ref, copies, divergence, seed, model)
        relation = {"relation": "star"}
    manifest = {
        "kind": "mutated", **relation, "seed": seed, "copies": copies, "divergence": divergence,
        "model": asdict(model), "reference": {"header": header, "length": len(ref), "sha256": sha256_of(ref)},
        "genome_divergence": [round(len(v) / len(ref), 6) for v in logs],
    }
    write_collection(out, genomes, logs, manifest, f"{relation['relation']} divergence={divergence} seed={seed}")
    write_pairwise(out / "pairwise.tsv", pairwise_truth(logs, len(ref)))
    if tree_height:
        (out / "tree.nwk").write_text(newick(copies, divergence, tree_height, seed, variation) + "\n")
    log(f"  {out}: {copies} genomes ({relation['relation']}), {sum(map(len, logs))} variants")


def make_control(length: int, copies: int, seed: int, out: Path) -> None:
    genomes = random_genomes(length, copies, seed)
    manifest = {"kind": "control", "seed": seed, "copies": copies, "length": length}
    write_collection(out, genomes, None, manifest, f"random seed={seed}")
    log(f"  {out}: {copies} random genomes of length {length}")


class WithVariantLogs:
    """The read and query samplers of this simulator, as the shared
    samples_for calls them: they add reference coordinates and recombinant
    queries from the variant logs."""

    def __init__(self, logs):
        self.logs = logs

    def reads(self, genomes, rng, num, length, error_rate, both_strands):
        return sample_reads(genomes, rng, num, length, error_rate, both_strands, self.logs[: len(genomes)])

    def queries(self, genomes, rng, num, length, mutations):
        return make_queries(genomes, self.logs, rng, num, length, mutations)


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

def cmd_fetch(args: argparse.Namespace) -> int:
    fetch_reference(args.out, args.accession, args.force)
    return 0


def cmd_genomes(args: argparse.Namespace) -> int:
    header, ref = load_reference(args.reference, args.ref_start, args.ref_length)
    make_genomes(header, ref, args.copies, args.divergence, args.seed, model_from(args), Path(args.out),
                 args.tree_height if args.relation != "star" else None,
                 args.branch_variation if args.relation == "uneven" else 0.0)
    return 0


def cmd_control(args: argparse.Namespace) -> int:
    length = args.length if args.length else len(load_reference(args.reference, args.ref_start, args.ref_length)[1])
    make_control(length, args.copies, args.seed, Path(args.out))
    return 0


def cmd_reads(args: argparse.Namespace) -> int:
    col = load_collection(args.collection, args.num_genomes)
    rng = rng_for(args.seed, "reads", len(col.genomes), args.length, args.error_rate)
    reads = sample_reads(col.genomes, rng, args.num, args.length, args.error_rate, args.both_strands,
                         load_variant_logs(args.collection, args.num_genomes))
    if not args.no_truth:
        add_truth(reads, col.genomes)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_reads(args.out, reads)
    log(f"wrote {args.out}.fasta and {args.out}.tsv ({len(reads)} reads)")
    return 0


def cmd_queries(args: argparse.Namespace) -> int:
    col = load_collection(args.collection, args.num_genomes)
    rng = rng_for(args.seed, "queries", len(col.genomes), args.length)
    queries = make_queries(col.genomes, load_variant_logs(args.collection, args.num_genomes), rng, args.num_per_class,
                           args.length, args.mutations, args.min_gap, args.max_gap)
    if not args.no_truth:
        add_truth(queries, col.genomes)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_queries(args.out, queries)
    counts = Counter(q.cls for q in queries)
    log(f"wrote {args.out}.fasta and {args.out}.tsv ({dict(counts)})")
    return 0


def cmd_suite(args: argparse.Namespace) -> int:
    if args.small:  # a scale that pure-Python indexes can handle
        args.ref_length = args.ref_length or 100_000
        args.num_reads = args.num_reads or 2000
        args.out = args.out or "data/old_synthetic_small"
    args.num_reads = args.num_reads or 10000
    args.out = args.out or "data/old_synthetic"
    out = Path(args.out)
    sizes = sorted(set(args.copies))
    top = max(sizes)
    model = model_from(args)
    start = time.time()
    header, ref = load_reference(args.reference, args.ref_start, args.ref_length)

    collections = []
    for relation in args.relations:
        for d in args.divergence:
            label = f"{relation}_d{d:g}"
            log(f"[{time.time() - start:5.0f}s] {relation} genomes at divergence {d:g}")
            make_genomes(header, ref, top, d, args.seed, model, out / label,
                         args.tree_height if relation != "star" else None,
                         args.branch_variation if relation == "uneven" else 0.0)
            collections.append(label)
    if not args.no_control:
        log(f"[{time.time() - start:5.0f}s] random control")
        make_control(len(ref), top, args.seed, out / "control")
        collections.append("control")

    for label in collections:
        log(f"[{time.time() - start:5.0f}s] reads and queries for {label}")
        col = load_collection(out / label)
        sampler = WithVariantLogs(load_variant_logs(out / label))
        for n, name, items, writer in samples_for(col.genomes, label, sizes, args, sampler.reads, sampler.queries):
            sub = out / label / f"n{n:03d}"
            sub.mkdir(parents=True, exist_ok=True)
            writer(sub / name, items)

    config = {k: v for k, v in vars(args).items() if k not in ("func", "command")}
    (out / "suite.json").write_text(json.dumps(config, indent=2) + "\n")
    log(f"[{time.time() - start:5.0f}s] done: {out}")
    return 0


# --------------------------------------------------------------------------
# argument parsing
# --------------------------------------------------------------------------

def _add_region(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ref-start", type=int, default=0, help="use the reference from this 0-based position")
    p.add_argument("--ref-length", type=int, help="use only this many reference bases")


def _add_model(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("mutation model")
    g.add_argument("--snp-frac", type=float, default=0.8, help="fraction of variants that are SNPs (default 0.8)")
    g.add_argument("--ins-frac", type=float, default=0.1, help="fraction that are insertions (default 0.1)")
    g.add_argument("--del-frac", type=float, default=0.1, help="fraction that are deletions (default 0.1)")
    g.add_argument("--max-indel", type=int, default=10, help="longest indel (default 10)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m archive.old_simulator", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch-reference", help="download the E. coli K-12 MG1655 reference")
    p.add_argument("--out", default=DEFAULT_REFERENCE)
    p.add_argument("--accession", default=ECOLI_ACCESSION)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("genomes", help="simulate mutated copies of a reference")
    p.add_argument("--reference", default=DEFAULT_REFERENCE)
    p.add_argument("--copies", type=int, required=True)
    p.add_argument("--divergence", type=float, required=True, help="per-site variant rate against the reference")
    p.add_argument("--seed", type=int, default=447)
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--relation", choices=["uneven", "tree", "star"], default="uneven",
                   help="how genomes are related: a tree with unequal branches (default), a tree with equal "
                        "branches, or independent copies")
    p.add_argument("--tree-height", type=int, default=4, help="levels in the tree; 2**height genomes per tree (default 4)")
    p.add_argument("--branch-variation", type=float, default=0.8,
                   help="for 'uneven': branch lengths are scaled by a factor in [1-V, 1+V] (default 0.8)")
    _add_region(p)
    _add_model(p)
    p.set_defaults(func=cmd_genomes)

    p = sub.add_parser("control", help="simulate unrelated random genomes")
    p.add_argument("--length", type=int, help="genome length (default: length of --reference)")
    p.add_argument("--reference", default=DEFAULT_REFERENCE)
    p.add_argument("--copies", type=int, required=True)
    p.add_argument("--seed", type=int, default=447)
    p.add_argument("--out", required=True, help="output directory")
    _add_region(p)
    p.set_defaults(func=cmd_control)

    p = sub.add_parser("reads", help="sample reads from a collection")
    p.add_argument("--collection", required=True, help="directory written by 'genomes' or 'control'")
    p.add_argument("--num-genomes", type=int, help="use only the first N genomes")
    p.add_argument("--num", type=int, default=10000)
    p.add_argument("--length", type=int, default=150)
    p.add_argument("--error-rate", type=float, default=0.0, help="per-base substitution rate")
    p.add_argument("--both-strands", action="store_true")
    p.add_argument("--seed", type=int, default=447)
    p.add_argument("--no-truth", action="store_true", help="skip the present_in and source_in columns")
    p.add_argument("--out", required=True, help="output prefix (writes PREFIX.fasta and PREFIX.tsv)")
    p.set_defaults(func=cmd_reads)

    p = sub.add_parser("queries", help="build query patterns from a collection")
    p.add_argument("--collection", required=True)
    p.add_argument("--num-genomes", type=int)
    p.add_argument("--num-per-class", type=int, default=250)
    p.add_argument("--length", type=int, default=100)
    p.add_argument("--mutations", type=int, default=1, help="substitutions per mutated query")
    p.add_argument("--min-gap", type=int, default=1, help="recombinants: min distance between switched variants")
    p.add_argument("--max-gap", type=int, help="recombinants: max distance between switched variants")
    p.add_argument("--seed", type=int, default=447)
    p.add_argument("--no-truth", action="store_true")
    p.add_argument("--out", required=True, help="output prefix")
    p.set_defaults(func=cmd_queries)

    p = sub.add_parser("suite", help="regenerate every synthetic dataset")
    p.add_argument("--reference", default=DEFAULT_REFERENCE)
    p.add_argument("--small", action="store_true",
                   help="small preset for pure-Python indexes: first 100 kb of the reference, 2000 reads, "
                        "written to data/old_synthetic_small")
    p.add_argument("--out", help="output directory (default data/old_synthetic)")
    p.add_argument("--copies", type=int, nargs="+", default=[1, 2, 4, 8, 16], help="collection sizes")
    p.add_argument("--divergence", type=float, nargs="+", default=[0.001, 0.01])
    p.add_argument("--relations", nargs="+", choices=["uneven", "tree", "star"], default=["uneven"],
                   help="how genomes are related: a tree with unequal branches (default), a tree with equal "
                        "branches, or independent copies; one collection per relation and divergence")
    p.add_argument("--tree-height", type=int, default=4)
    p.add_argument("--branch-variation", type=float, default=0.8,
                   help="for 'uneven' collections: branch lengths are scaled by a factor in [1-V, 1+V] (default 0.8)")
    p.add_argument("--no-control", action="store_true")
    p.add_argument("--num-reads", type=int, help="reads per set (default 10000)")
    p.add_argument("--read-length", type=int, default=150)
    p.add_argument("--read-error-rates", type=float, nargs="+", default=[0.0, 0.01])
    p.add_argument("--both-strands", action="store_true")
    p.add_argument("--num-queries", type=int, default=250, help="queries per class")
    p.add_argument("--query-length", type=int, default=100)
    p.add_argument("--mutations", type=int, default=1)
    p.add_argument("--no-truth", action="store_true")
    p.add_argument("--seed", type=int, default=447)
    _add_region(p)
    _add_model(p)
    p.set_defaults(func=cmd_suite)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
