"""The colored de Bruijn graph: experiments by itself and against the BWT methods.

    python -m experiments.debruijn_colored run     # small collections, about 10 minutes
    python -m experiments.debruijn_colored full    # full-size collection, about 25 minutes, needs ~20 GB
    python -m experiments.debruijn_colored plot    # draw every figure from saved results

All methods answer the same question, how similar every pair of genomes is:

de Bruijn   similarity = shared k-mers / all k-mers of the pair (intersection
            over union), from pangenome.colored_debruijn
naive BWT   distance from the run count of a separate BWT per pair, built by
            prefix doubling (pangenome.bwt.similarity, method naive). The BWT
            methods index every genome with its reverse complement, and so
            does the graph (a k-mer and its reverse complement are one node),
            except in the k sweep.
SA-IS BWT   the same distance from one BWT of the whole collection, built by
            SA-IS, and one sweep (pangenome.bwt.similarity, builder sais)

The two BWT methods give identical run counts, so they differ in cost only.
Measurements already saved are kept: run and full only measure what is missing
from scaling.tsv and full_scale.tsv, so a method can be added later.

run   uses the 100 kb ALF collections in data/alf_small (16 genomes each;
      python -m alfsim suite --small) and, for unrelated genomes, 16 random
      genomes of the same length:

      k sweep     size, branching and accuracy of the forward-strand graph
                  (pangenome.colored_debruijn.graph) for a range of k
      spectrum    how many k-mers are in exactly 1, 2, ..., 16 genomes
      growth      graph nodes and BWT runs as genomes are added one at a time
      accuracy    both measures against the true distance of every pair
      scaling     time and memory of every method against genome length,
                  number of genomes, and divergence (as in
                  experiments.bwt_similarity_scaling: ALF genomes from the
                  start of E. coli K-12)

full  runs each method once on data/alf/d0.01 (16 genomes of
      4.6 Mb), each in its own process, recording time and peak memory.

True distances come from sequences.collection.load_truth: for ALF data,
differing columns per site on ALF's true alignments.

Results and figures go to results/debruijn_colored_alf/.
(archive/results/debruijn_colored_old_simulator/ holds the earlier run: old simulator, forward strand.)
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np

from sequences.collection import TRUTH_KINDS, load_truth, read_genomes
from pangenome.bwt.construction import build_bwt
from pangenome.bwt.similarity import similarity, similarity_naive
from pangenome.bwt.text import count_runs
from pangenome.colored_debruijn.canonical import ColorTable
from pangenome.colored_debruijn.graph import build_graph
from pangenome.scoring import spearman
from pangenome.colored_debruijn.similarity import DEFAULT_K, color_patterns, measures, shared_kmers, similarity_debruijn

from .alf_data import CONTROL as RANDOM_CONTROL
from .alf_data import collection_genomes, reference_sequence, sweep_genomes
from .common import log, measure, read_records, run_process, write_table

OUT = Path("results/debruijn_colored_alf")
LOW, HIGH, CONTROL = "d0.001", "d0.01", "control"
SMALL = {LOW: "data/alf_small/d0.001", HIGH: "data/alf_small/d0.01", CONTROL: RANDOM_CONTROL}
FULL = "data/alf/d0.01"

K_SWEEP = [7, 9, 11, 13, 15, 21, 31, 41, 51, 63]
SIZE_SWEEP = [50_000, 100_000, 200_000, 400_000, 800_000]
COUNT_SWEEP = [2, 4, 8, 16, 32]
VARIETY_SWEEP = [("identical", 0.0), ("0.01%", 0.0001), ("0.1%", 0.001), ("1%", 0.01), ("10%", 0.1),
                 ("unrelated", None)]


def true_distances(collection: str, d: int) -> np.ndarray:
    loaded = load_truth(collection, d)
    if loaded is None:
        raise SystemExit(f"{collection} has no true distances")
    return loaded[0]


def truth_kind(collection: str) -> str:
    """What the true distance of this collection measures, for figure notes."""
    loaded = load_truth(collection, 2)
    return TRUTH_KINDS[loaded[1]] if loaded else "unknown"


# --------------------------------------------------------------------------
# run: small collections
# --------------------------------------------------------------------------

def k_sweep() -> None:
    rows = []
    for name in (LOW, HIGH):
        collection = SMALL[name]
        genomes = read_genomes(collection, None)
        d = len(genomes)
        truth = true_distances(collection, d)
        iu = np.triu_indices(d, 1)
        for k in K_SWEEP:
            start = time.perf_counter()
            colors, edges = build_graph(genomes, k)
            seconds = time.perf_counter() - start
            res = measures(shared_kmers(color_patterns(colors), d))
            edge_count = 0
            branching = 0
            for targets in edges.values():
                edge_count += len(targets)
                if len(targets) > 1:
                    branching += 1
            rank = -spearman(res["similarity"][iu], truth[iu])
            rows.append([name, k, len(colors), edge_count, branching, f"{seconds:.3f}",
                         f"{res['similarity'][iu].min():.6g}", f"{res['similarity'][iu].max():.6g}", f"{rank:.4f}"])
            log(f"k sweep  {name}  k={k:2d}  {len(colors):8d} nodes  {branching:7d} branching  Spearman {rank:.3f}")
    write_table(OUT / "k_sweep.tsv", ["collection", "k", "nodes", "edges", "branching_nodes", "build_seconds",
                                      "min_similarity", "max_similarity", "spearman"], rows)


def spectrum_and_growth() -> None:
    spectrum, growth = [], []
    for name in (LOW, HIGH, CONTROL):
        genomes = collection_genomes(SMALL[name])
        d = len(genomes)
        colors = ColorTable.build(genomes, DEFAULT_K).colors
        in_exactly = [0] * (d + 1)   # k-mers found in exactly j genomes
        first_seen = [0] * d         # k-mers whose lowest-numbered genome is j
        for members in colors.values():
            in_exactly[len(members)] += 1
            first_seen[min(members)] += 1
        for j in range(1, d + 1):
            spectrum.append([name, j, in_exactly[j]])
        nodes = 0
        bases = 0
        for j in range(1, d + 1):
            # a k-mer is in the graph of the first j genomes if one of them has it
            nodes += first_seen[j - 1]
            bases += len(genomes[j - 1])
            runs = count_runs(build_bwt(genomes[:j], both_strands=True)[0])
            growth.append([name, j, bases, nodes, runs])
        log(f"spectrum and growth  {name}  {len(colors)} nodes, {growth[-1][4]} runs")
    write_table(OUT / "color_spectrum.tsv", ["collection", "genomes_sharing", "kmers"], spectrum)
    write_table(OUT / "growth.tsv", ["collection", "genomes", "bases", "nodes", "runs"], growth)


def accuracy_rows(collection: str, label: str, debruijn: np.ndarray, bwt: np.ndarray) -> list[list]:
    d = len(debruijn)
    truth = true_distances(collection, d)
    rows = []
    for a in range(d):
        for b in range(a + 1, d):
            rows.append([label, a, b, f"{truth[a, b]:.8g}", f"{debruijn[a, b]:.8g}", f"{bwt[a, b]:.8g}"])
    return rows


ACCURACY_COLUMNS = ["collection", "genome_a", "genome_b", "true_distance", "debruijn_similarity", "bwt_distance"]


def accuracy() -> None:
    rows = []
    for name in (LOW, HIGH):
        collection = SMALL[name]
        genomes = read_genomes(collection, None)
        debruijn = similarity_debruijn(genomes, DEFAULT_K)["similarity"]
        bwt = similarity_naive(genomes)["distance"]
        rows += accuracy_rows(collection, name, debruijn, bwt)
        log(f"accuracy  {name}")
    write_table(OUT / "accuracy.tsv", ACCURACY_COLUMNS, rows)


def run_debruijn(genomes: list[str]) -> None:
    similarity_debruijn(genomes, DEFAULT_K)


def run_naive_bwt(genomes: list[str]) -> None:
    similarity_naive(genomes)


def run_sais_bwt(genomes: list[str]) -> None:
    similarity(genomes, builder="sais")


def scaling() -> None:
    reference = reference_sequence()
    points = [("size", f"{m}", m, 8, 0.01) for m in SIZE_SWEEP]
    points += [("count", f"{d}", 100_000, d, 0.01) for d in COUNT_SWEEP]
    points += [("variety", label, 400_000, 8, div) for label, div in VARIETY_SWEEP]
    methods = [("debruijn", run_debruijn), ("naive_bwt", run_naive_bwt), ("sais_bwt", run_sais_bwt)]
    columns = ["sweep", "label", "genome_length", "num_genomes", "divergence", "method", "seconds", "peak_bytes"]
    saved = {}
    if (OUT / "scaling.tsv").exists():
        for row in read_records(OUT / "scaling.tsv"):
            saved[row["sweep"], row["label"], row["method"]] = [row[c] for c in columns]
    run_sais_bwt(sweep_genomes(reference, 2000, 3, 0.01))  # compile the numba loops before timing
    rows = []
    for sweep, label, length, count, divergence in points:
        genomes = None
        for method, compute in methods:
            if (sweep, label, method) in saved:
                rows.append(saved[sweep, label, method])
                continue
            if genomes is None:
                genomes = sweep_genomes(reference, length, count, divergence)
            seconds, peak = measure(compute, genomes)
            rows.append([sweep, label, length, count, "-" if divergence is None else divergence, method,
                         f"{seconds:.3f}", peak])
            log(f"scaling  {sweep:8s}{label:>10s}  {method:10s}  {seconds:8.2f} s  {peak / 1e6:9.1f} MB")
    write_table(OUT / "scaling.tsv", columns, rows)


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    k_sweep()
    spectrum_and_growth()
    accuracy()
    scaling()


# --------------------------------------------------------------------------
# full: one full-size collection, each method in its own process
# --------------------------------------------------------------------------


def matrix_from(path: Path) -> np.ndarray:
    lines = path.read_text().splitlines()[1:]
    return np.array([[float(v) for v in line.split("\t")[1:]] for line in lines])


def full() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    genomes = read_genomes(FULL, None)
    d = len(genomes)
    bases = sum(len(g) for g in genomes)
    del genomes
    debruijn_out = OUT / "full_debruijn"
    bwt_out = OUT / "full_naive_bwt"
    sais_out = OUT / "full_sais_bwt"
    columns = ["method", "collection", "genomes", "bases", "seconds", "peak_rss_bytes", "host"]
    saved = {}
    if (OUT / "full_scale.tsv").exists():
        for row in read_records(OUT / "full_scale.tsv"):
            saved[row["method"]] = [row[c] for c in columns]
    rows = []
    jobs = [("debruijn", ["pangenome.colored_debruijn.similarity", "--collection", FULL, "--k", str(DEFAULT_K),
                          "--out", str(debruijn_out)]),
            ("naive_bwt", ["pangenome.bwt.similarity", "--method", "naive", "--collection", FULL, "--out", str(bwt_out)]),
            ("sais_bwt", ["pangenome.bwt.similarity", "--builder", "sais", "--collection", FULL, "--out", str(sais_out)])]
    for method, arguments in jobs:
        if method in saved:
            rows.append(saved[method])
            continue
        seconds, peak = run_process([sys.executable, "-m"] + arguments, quiet=False)
        rows.append([method, FULL, d, bases, f"{seconds:.1f}", peak, platform.node()])
        log(f"full  {method:10s}  {seconds:8.1f} s  {peak / 1e9:6.2f} GB")
        write_table(OUT / "full_scale.tsv", columns, rows)
    write_table(OUT / "full_scale.tsv", columns, rows)
    same = np.array_equal(matrix_from(bwt_out / "distance_matrix.tsv"), matrix_from(sais_out / "distance_matrix.tsv"))
    log(f"naive and SA-IS BWT distance matrices identical: {same}")
    if not same:
        raise SystemExit("the two BWT methods disagree")
    write_table(OUT / "accuracy_full.tsv", ACCURACY_COLUMNS,
                accuracy_rows(FULL, "full", matrix_from(debruijn_out / "similarity_matrix.tsv"),
                              matrix_from(bwt_out / "distance_matrix.tsv")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.debruijn_colored", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "full", "plot"])
    args = parser.parse_args(argv)
    if args.command == "run":
        run()
    if args.command == "full":
        full()
    if args.command in ("run", "plot"):
        from .debruijn_colored_figures import plot  # here: that module imports this one

        plot()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
