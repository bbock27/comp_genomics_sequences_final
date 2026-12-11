"""Both questions on real genomes: 50 complete E. coli chromosomes from NCBI.

    python -m experiments.real_genomes --skani /path/to/skani   # the reference, run once first (a second)
    python -m experiments.real_genomes                          # about 30 minutes, needs about 10 GB
    python -m experiments.real_genomes --only reads             # one part: similarity, reads or held_out
    python -m experiments.real_genomes --plot                   # only redraw the figures

The collection is data/real/ecoli (see realdata/README.md). Unlike the ALF
collections it has no true distances, so the reference is skani
(https://github.com/bluenote-1577/skani, not part of this project). skani
aligns every pair and reports
    ani       average nucleotide identity (%) over the sequence that aligns
    aligned   share of each genome that aligns to the other (%)
We turn these into two reference distances:
    identity  100 - ani
    content   100 - the mean of the two aligned shares
skani is an estimate too, so agreeing with it means two methods agree, not
that either matches a known truth.

similarity   every pair of the 50 genomes by both measures, as in
             similarity_accuracy.py, scored against both reference distances
             and against each other. The BWT distance comes from one BWT per
             pair (SA-IS, one process per core) because a single BWT of 50
             genomes of 5 Mb does not fit in memory here. The run counts are
             the same either way.
reads        as read_assignment.py, on the first 2, 4, 8 and 16 genomes
held_out     as held_out_reads.py, on the first 16 genomes. The nearest
             relatives are the genomes at the smallest identity distance.

Writes to results/real_genomes/: reference.tsv, similarity_pairs.tsv,
similarity.tsv, assignment.tsv, held_out.tsv, and a figure for each part.
"""

import argparse
import os
import subprocess
import tempfile
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pangenome.scoring import agreement
from pangenome.data.collection import genome_name, read_genomes
from pangenome.bwt import BwtIndex
from pangenome.bwt.construction import bwt_sais

from . import held_out_reads
from .helpers import (COLORS, METHODS, NAMES, assignment_rows, build_index, held_out_rows, plot_scores, read_table,
                      warm_up, write_table)

OUT = Path("results/real_genomes")
COLLECTION = "data/real/ecoli"
LABEL = "real E. coli"
SIMILARITY_GENOMES = 50
SIZES = [2, 4, 8, 16]
NUM_READS = 5000
ERROR_RATES = [0.0, 0.01, 0.02, 0.05]
HELD_OUT_GENOMES = 16
HELD_OUT_READS = 2000
HELD_OUT_ERROR_RATES = [0.0, 0.01]


# ---------------------------------------------------------------- the reference

def run_skani(skani):
    """Run skani on every pair of genomes and save ani and the two aligned shares as reference.tsv."""
    genomes = read_genomes(COLLECTION, None)
    with tempfile.TemporaryDirectory() as work:
        files = []
        for i, genome in enumerate(genomes):
            files.append(f"{work}/{genome_name(i)}.fa")
            Path(files[-1]).write_text(f">{genome_name(i)}\n{genome}\n")
        subprocess.run([skani, "triangle", "-t", str(os.cpu_count()), "-E", "-o", f"{work}/pairs.tsv"] + files,
                       check=True, capture_output=True)
        lines = Path(f"{work}/pairs.tsv").read_text().splitlines()
    header = lines[0].split("\t")
    rows = []
    for line in lines[1:]:
        cell = dict(zip(header, line.split("\t")))
        a, b = Path(cell["Ref_file"]).stem, Path(cell["Query_file"]).stem
        aligned_a, aligned_b = cell["Align_fraction_ref"], cell["Align_fraction_query"]
        if a > b:
            a, b, aligned_a, aligned_b = b, a, aligned_b, aligned_a
        rows.append((a, b, cell["ANI"], aligned_a, aligned_b))
    rows.sort()
    write_table(OUT / "reference.tsv",
                [dict(zip(["genome_a", "genome_b", "ani", "aligned_a", "aligned_b"], row)) for row in rows])
    print(f"wrote {OUT / 'reference.tsv'}: {len(rows)} pairs of {len(genomes)} genomes")


def reference_distances(d):
    """The two reference distance matrices of the first d genomes, as (identity, content)."""
    if not (OUT / "reference.tsv").exists():
        raise SystemExit(f"{OUT / 'reference.tsv'} not found; run with --skani /path/to/skani first")
    table = read_table(OUT / "reference.tsv")
    identity = np.full((d, d), np.nan)
    content = np.full((d, d), np.nan)
    np.fill_diagonal(identity, 0.0)
    np.fill_diagonal(content, 0.0)
    for row in table.itertuples():
        i, j = int(row.genome_a[1:]), int(row.genome_b[1:])  # g007 -> 7
        if i < d and j < d:
            identity[i, j] = identity[j, i] = 100 - row.ani
            content[i, j] = content[j, i] = 100 - (row.aligned_a + row.aligned_b) / 2
    if np.isnan(identity).any():  # skani leaves out pairs it finds too distant
        raise SystemExit(f"{OUT / 'reference.tsv'} does not cover every pair of the first {d} genomes")
    return identity, content


# ---------------------------------------------------------------- the three parts

def similarity():
    d = SIMILARITY_GENOMES
    identity, content = reference_distances(d)
    genomes = read_genomes(COLLECTION, d)
    distance = {}
    seconds = {}
    start = time.perf_counter()
    distance["debruijn"] = build_index("debruijn", genomes).distances()
    seconds["debruijn"] = time.perf_counter() - start
    start = time.perf_counter()
    distance["bwt"] = BwtIndex.similarity_naive(genomes, builder=bwt_sais, workers=os.cpu_count(), progress=True)["distance"]
    seconds["bwt"] = time.perf_counter() - start

    pairs = []
    for a in range(d):
        for b in range(a + 1, d):
            pairs.append({"genome_a": genome_name(a), "genome_b": genome_name(b),
                          "identity_distance": round(identity[a, b], 2), "content_distance": round(content[a, b], 2),
                          "bwt": float(distance["bwt"][a, b]), "debruijn": float(distance["debruijn"][a, b])})
    write_table(OUT / "similarity_pairs.tsv", pairs)

    targets = {"identity": identity, "content": content, "bwt": distance["bwt"], "debruijn": distance["debruijn"]}
    comparisons = [("bwt", "identity"), ("bwt", "content"), ("bwt", "debruijn"), ("debruijn", "identity"),
                   ("debruijn", "content"), ("debruijn", "bwt"), ("content", "identity")]
    rows = []
    for measure, against in comparisons:
        correlation, nearest_right = agreement(targets[measure], targets[against])
        rows.append({"genomes": d, "pairs": len(pairs), "measure": measure, "against": against,
                     "spearman": round(correlation, 4), "nearest_right": nearest_right,
                     "seconds": round(seconds[measure], 1) if measure in seconds else ""})
        print(f"{measure:8s} against {against:8s}  Spearman {correlation:.3f}  nearest neighbour agrees for "
              f"{nearest_right}/{d}", flush=True)
    write_table(OUT / "similarity.tsv", rows)


def reads():
    rows = []
    for size in SIZES:
        for row in assignment_rows(read_genomes(COLLECTION, size), LABEL, ERROR_RATES, NUM_READS):
            rows.append({"collection": LABEL, **row})
        write_table(OUT / "assignment.tsv", rows)


def held_out():
    d = HELD_OUT_GENOMES
    identity, _content = reference_distances(d)
    genomes = read_genomes(COLLECTION, d)
    rows = [{"collection": LABEL, **row}
            for row in held_out_rows(genomes, identity, LABEL, HELD_OUT_ERROR_RATES, HELD_OUT_READS)]
    write_table(OUT / "held_out.tsv", rows)


# ---------------------------------------------------------------- figures

def plot_similarity():
    pairs = read_table(OUT / "similarity_pairs.tsv")
    summary = read_table(OUT / "similarity.tsv")
    references = [("identity", "100 - identity of the aligned sequence (%)"),
                  ("content", "Sequence that does not align to the other genome (%)")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey="row")
    for row, method in enumerate(METHODS):
        for col, (against, xlabel) in enumerate(references):
            ax = axes[row][col]
            ax.scatter(pairs[f"{against}_distance"], pairs[method], s=6, alpha=0.4, color=COLORS[method])
            score = summary[(summary["measure"] == method) & (summary["against"] == against)].iloc[0]
            ax.set_title(f"{NAMES[method]} distance: Spearman {score['spearman']:.3f}", fontsize=10)
            ax.set_xlabel(xlabel)
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel("Distance by the measure")
    fig.suptitle(f"One point per pair of {summary['genomes'].iloc[0]} E. coli genomes, against skani")
    fig.tight_layout()
    fig.savefig(OUT / "similarity.png", dpi=200)
    print(f"wrote {OUT / 'similarity.png'}")


def plot_reads():
    """Left column: 16 genomes, by error rate. Right column: reads with 1% errors, by number of genomes."""
    table = read_table(OUT / "assignment.tsv")
    views = [("error_rate", table[table["genomes"] == SIZES[-1]], f"{SIZES[-1]} genomes in the index",
              "Substitution errors per base in the reads", [f"{rate:.0%}" for rate in ERROR_RATES]),
             ("genomes", table[table["error_rate"] == 0.01], "Reads with 1% errors", "Genomes in the index", SIZES)]
    panels = []
    for along, view, subtitle, xlabel, ticks in views:
        lines = [(NAMES[m], COLORS[m], view[view["method"] == m].sort_values(along)) for m in METHODS]
        panels.append((subtitle, xlabel, ticks, lines))
    plot_scores(OUT / "reads.png", panels)


def plot_held_out():
    table = read_table(OUT / "held_out.tsv")
    table["unassigned_share"] = table["unassigned"] / table["reads"]
    panels = [("spearman", "Rank correlation of read share\nwith identity"),
              ("reads_with_nearest", "Share of reads assigned to\na nearest relative"),
              ("unassigned_share", "Share of reads assigned to\nno genome")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, (column, title) in zip(axes, panels):
        held_out_reads.plot_groups(ax, table, column)
        ax.set_title(title, fontsize=10)
    fig.suptitle(f"Each of {HELD_OUT_GENOMES} E. coli genomes left out in turn; one point per genome, bar = mean")
    fig.tight_layout()
    fig.savefig(OUT / "held_out.png", dpi=200)
    print(f"wrote {OUT / 'held_out.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skani", help="path to the skani binary: make the reference table and stop")
    parser.add_argument("--only", choices=["similarity", "reads", "held_out"], help="run only this part")
    parser.add_argument("--plot", action="store_true", help="only redraw the figures from the saved tables")
    args = parser.parse_args()
    if not Path(COLLECTION).exists():
        raise SystemExit(f"{COLLECTION} not found; see realdata/README.md")
    if args.skani:
        run_skani(args.skani)
    elif not args.plot:
        warm_up()
        if args.only in (None, "similarity"):
            similarity()
        if args.only in (None, "reads"):
            reads()
        if args.only in (None, "held_out"):
            held_out()
    if not args.skani:
        for table, draw in [("similarity.tsv", plot_similarity), ("assignment.tsv", plot_reads),
                            ("held_out.tsv", plot_held_out)]:
            if (OUT / table).exists():
                draw()
