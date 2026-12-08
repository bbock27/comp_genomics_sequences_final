"""Command-line interface: python -m alfsim <command> ...

Commands
--------
install   download the pinned ALF stand-alone release into alf_tools/
genomes   evolve a reference into a set of related genomes with ALF
suite     'genomes' for a grid of divergences
samples   reads and query patterns with ground truth, drawn from an ALF run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from sequences.collection import load_collection
from sequences.reference import DEFAULT_REFERENCE, ECOLI_ACCESSION, fetch_reference, load_reference
from sequences.sampling import samples_for
from sequences.seq import sha256_of, write_fasta

from . import __version__
from .ingest import RUN_NAME as INGEST_RUN_NAME, find_run
from .alf import (
    ALF_SHA256, ALF_URL, ALF_VERSION, INDEL_MODELS, NUCLEOTIDE_MODELS, RUN_NAME, AlfError, AlfParams, alf_home,
    base_frequencies, darwin_binary, install, locus_id, render_params, run_alf, split_loci, write_root_db,
)


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def make_genomes(args: argparse.Namespace, divergence: float, out: Path) -> Path:
    """Prepare ALF's input in ``out`` and run it. ALF's files land in out/alf/."""
    home = alf_home(args.alf_home)
    darwin_binary(home)  # fail before any work if ALF is missing
    if (out / RUN_NAME).exists():
        raise SystemExit(f"{out / RUN_NAME} already exists; choose another --out or remove it first")
    header, ref = load_reference(args.reference, args.ref_start, args.ref_length)
    loci = split_loci(ref, args.locus_length)
    out.mkdir(parents=True, exist_ok=True)
    out = out.resolve()
    write_fasta(out / "root_loci.fasta", ((locus_id(i, s, len(b)), b) for i, (s, b) in enumerate(loci)))
    write_root_db(out / "root.db", loci)

    params = AlfParams(
        root_db=str(out / "root.db"), species=args.species, divergence=divergence, seed=args.seed,
        tree_file=str(Path(args.tree).resolve()) if args.tree else None,
        birth_rate=args.birth_rate, death_rate=args.death_rate, ultrametric=args.ultrametric,
        subst_model=args.subst_model, subst_params=args.subst_params or default_subst_params(args.subst_model),
        frequencies=base_frequencies(ref), indel_rate=args.indel_rate, indel_model=args.indel_model,
        indel_params=args.indel_params, max_indel=args.max_indel, duplication_rate=args.duplication_rate,
        loss_rate=args.loss_rate, lgt_rate=args.lgt_rate, inversion_rate=args.inversion_rate,
        translocation_rate=args.translocation_rate, outputs=tuple(args.outputs),
    )
    params_file = out / "alf-params.drw"
    params_file.write_text(render_params(params))
    run = {
        "kind": "alf", "alfsim_version": __version__,
        "alf": {"version": ALF_VERSION, "url": ALF_URL, "sha256": ALF_SHA256},
        "reference": {"header": header, "length": len(ref), "sha256": sha256_of(ref)},
        "loci": len(loci), "locus_length": args.locus_length, "params": asdict(params),
        "note": "ALF's own output is in alf/, unmodified. One FASTA per species (alf/DB/SE###_dna.fa), "
                "one record per locus.",
    }
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")

    start = time.time()
    log(f"  running ALF: {len(loci)} loci, {len(ref)} bases, divergence {divergence:g} -> {out}")
    try:
        run_dir = run_alf(params_file, out, home)
    except AlfError as error:
        raise SystemExit(str(error))
    species = sorted(run_dir.glob("DB/SE*_dna.fa"))
    log(f"  {run_dir}: {len(species)} genomes in {time.time() - start:.0f} s")
    return run_dir


def default_subst_params(model: str) -> list[float]:
    """Transitions twice as fast as transversions; GTR gets equal rates."""
    return {"HKY": [2.0, 1.0], "F84": [2.0, 1.0], "TN93": [2.0, 2.0, 1.0], "GTR": [1.0] * 6}[model]


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

def cmd_fetch(args: argparse.Namespace) -> int:
    fetch_reference(args.out, args.accession, args.force)
    return 0


def cmd_install(args: argparse.Namespace) -> int:
    try:
        home = install(args.alf_home, args.force)
        binary = darwin_binary(home)
    except AlfError as error:
        raise SystemExit(str(error))
    log(f"ALF {ALF_VERSION} is in {home} (interpreter: {binary.name})")
    return 0


def cmd_genomes(args: argparse.Namespace) -> int:
    make_genomes(args, args.divergence, Path(args.out))
    return 0


def cmd_suite(args: argparse.Namespace) -> int:
    if args.small:
        args.ref_length = args.ref_length or 100_000
        args.out = args.out or "data/alf_small"
    args.out = args.out or "data/alf"
    out = Path(args.out)
    start = time.time()
    for d in args.divergence:
        log(f"[{time.time() - start:5.0f}s] ALF genomes at divergence {d:g}")
        make_genomes(args, d, out / f"d{d:g}")
    config = {k: v for k, v in vars(args).items() if k not in ("func", "command")}
    (out / "suite.json").write_text(json.dumps(config, indent=2) + "\n")
    log(f"[{time.time() - start:5.0f}s] done: {out}")
    return 0


def cmd_samples(args: argparse.Namespace) -> int:
    """Reads and queries for each collection size, in the files and columns
    'python -m realdata samples' also writes. They go next to the
    ALF run, never into it."""
    run = find_run(args.collection)
    if run is None:
        raise SystemExit(f"{args.collection} is not an ALF run (no DB/SE###_dna.fa)")
    if args.out:
        out = Path(args.out)
    elif run.name == INGEST_RUN_NAME:
        out = run.parent
    else:
        raise SystemExit("--out is needed for an ALF run that was not made by 'python -m alfsim genomes'")
    col = load_collection(run)
    total = len(col.genomes)
    sizes = sorted({n for n in args.copies if n < total} | {total})
    log(f"sampling reads and queries from {total} genomes for sizes {sizes} ...")
    label = f"alf/{out.name}"
    for n, name, items, writer in samples_for(col.genomes, label, sizes, args):
        sub = out / f"n{n:03d}"
        sub.mkdir(parents=True, exist_ok=True)
        writer(sub / name, items)
    samples = {
        "run": str(run), "sizes": sizes, "seed": args.seed, "num_reads": args.num_reads,
        "read_length": args.read_length, "read_error_rates": args.read_error_rates,
        "both_strands": args.both_strands, "num_queries_per_class": args.num_queries,
        "query_length": args.query_length, "mutations": args.mutations,
        "query_classes": ["present", "mutated", "random"],
        "note": "Genome g00i is ALF species SE00(i+1); a genome is its locus records joined in file order. "
                "ref_offset is -1: an ALF run has no reference coordinates.",
    }
    (out / "samples.json").write_text(json.dumps(samples, indent=2) + "\n")
    log(f"wrote {', '.join(f'n{n:03d}' for n in sizes)} under {out}")
    return 0


# --------------------------------------------------------------------------
# argument parsing
# --------------------------------------------------------------------------

def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--alf-home", help="ALF install directory (default: $ALF_HOME, else alf_tools/ALF_standalone)")
    p.add_argument("--reference", default=DEFAULT_REFERENCE, help=f"root genome FASTA (default {DEFAULT_REFERENCE})")
    p.add_argument("--ref-start", type=int, default=0, help="use the reference from this 0-based position")
    p.add_argument("--ref-length", type=int, help="use only this many reference bases")
    p.add_argument("--locus-length", type=int, default=5000,
                   help="the reference is cut into consecutive loci of this many bases (default 5000)")
    p.add_argument("--seed", type=int, default=0, help="ALF random seed (default 0)")

    g = p.add_argument_group("species tree")
    g.add_argument("--species", type=int, default=16, help="number of genomes (default 16)")
    g.add_argument("--tree", help="Newick tree in substitutions per site, instead of a random birth-death tree")
    g.add_argument("--birth-rate", type=float, default=0.01, help="birth-death tree: birth rate (default 0.01)")
    g.add_argument("--death-rate", type=float, default=0.001, help="birth-death tree: death rate (default 0.001)")
    g.add_argument("--ultrametric", action="store_true", help="keep every leaf at the same depth")

    g = p.add_argument_group("sequence evolution")
    g.add_argument("--subst-model", choices=sorted(NUCLEOTIDE_MODELS), default="HKY",
                   help="nucleotide substitution model (default HKY)")
    g.add_argument("--subst-params", type=float, nargs="+",
                   help="rate parameters of the model (default: transitions twice as fast as transversions)")
    g.add_argument("--indel-rate", type=float, default=0.125,
                   help="insertions, and separately deletions, per substitution (default 0.125; 0 turns indels off)")
    g.add_argument("--indel-model", choices=sorted(INDEL_MODELS), default="GEOM",
                   help="indel length distribution (default GEOM)")
    g.add_argument("--indel-params", type=float, nargs="+", default=[0.5],
                   help="parameters of the length distribution (default 0.5: geometric, mean 2)")
    g.add_argument("--max-indel", type=int, default=10, help="longest indel (default 10)")

    g = p.add_argument_group("locus-level events (rates per locus per substitution per site; default off)")
    g.add_argument("--duplication-rate", type=float, default=0.0)
    g.add_argument("--loss-rate", type=float, default=0.0)
    g.add_argument("--lgt-rate", type=float, default=0.0, help="lateral transfer of single loci")
    g.add_argument("--inversion-rate", type=float, default=0.0)
    g.add_argument("--translocation-rate", type=float, default=0.0)

    p.add_argument("--outputs", nargs="+", default=["Fasta", "Newick", "MSA"],
                   help="ALF simOutput values (default: Fasta Newick MSA; also GeneTrees, Ancestral, DarwinDB, ...)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m alfsim", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch-reference", help="download the E. coli K-12 MG1655 reference")
    p.add_argument("--out", default=DEFAULT_REFERENCE)
    p.add_argument("--accession", default=ECOLI_ACCESSION)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("install", help="download ALF into alf_tools/")
    p.add_argument("--alf-home", help="install directory (default: $ALF_HOME, else alf_tools/ALF_standalone)")
    p.add_argument("--force", action="store_true", help="download again even if ALF is already there")
    p.set_defaults(func=cmd_install)

    p = sub.add_parser("genomes", help="evolve the reference into related genomes")
    _add_common(p)
    p.add_argument("--divergence", type=float, default=0.01,
                   help="substitutions per site from the root to the deepest leaf (default 0.01)")
    p.add_argument("--out", required=True, help="output directory")
    p.set_defaults(func=cmd_genomes)

    p = sub.add_parser("suite", help="genomes for a grid of divergences")
    _add_common(p)
    p.add_argument("--divergence", type=float, nargs="+", default=[0.001, 0.01],
                   help="one collection per value (default 0.001 0.01)")
    p.add_argument("--small", action="store_true", help="first 100 kb of the reference, written to data/alf_small")
    p.add_argument("--out", help="output directory (default data/alf)")
    p.set_defaults(func=cmd_suite)

    # same defaults as 'python -m realdata samples'
    p = sub.add_parser("samples", help="reads and queries with ground truth from an ALF run")
    p.add_argument("--collection", required=True, help="ALF run, or the directory 'genomes' wrote around it")
    p.add_argument("--out", help="where the nNNN/ directories go (default: next to the run's alf/ directory)")
    p.add_argument("--copies", type=int, nargs="+", default=[1, 2, 4, 8, 16],
                   help="collection sizes (the first N genomes); the full collection is always included")
    p.add_argument("--num-reads", type=int, default=10000)
    p.add_argument("--read-length", type=int, default=150)
    p.add_argument("--read-error-rates", type=float, nargs="+", default=[0.0, 0.01])
    p.add_argument("--both-strands", action="store_true")
    p.add_argument("--num-queries", type=int, default=250, help="queries per class")
    p.add_argument("--query-length", type=int, default=100)
    p.add_argument("--mutations", type=int, default=1)
    p.add_argument("--no-truth", action="store_true")
    p.add_argument("--seed", type=int, default=447)
    p.set_defaults(func=cmd_samples)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
