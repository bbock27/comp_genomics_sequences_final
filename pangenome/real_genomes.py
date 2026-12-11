"""Both questions on real genomes using 50 complete E. coli chromosomes from NCBI (data/real/ecoli).

    python pangenome/real_genomes.py --skani /path/to/skani   # the reference, run once first (a second)
    python pangenome/real_genomes.py                          # the BWT half: about 30 minutes, needs about 10 GB
    python pangenome/real_genomes.py --graph                  # with the de Bruijn graph too: needs about 15 GB more
    python pangenome/real_genomes.py --only reads             # one part: similarity, reads or held_out
    python pangenome/real_genomes.py --plot                   # only redraw the figures

There are no true distances, so the reference is skani
(https://github.com/bluenote-1577/skani) turned into two distances:
    identity  100 - ani (average nucleotide identity, %)
    content   100 - the mean of the two aligned shares (%)

"""

import argparse
import multiprocessing
import os
import subprocess
import tempfile
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import bwt
import debruijn
from data import agreement, genome_name, load_collection, read_table, saved_rows, write_table
from held_out_reads import held_out_rows, plot_groups
from read_assignment import COLORS, K, METHODS, NAMES, assignment_rows, plot_scores, warm_up

OUT = Path("pangenome/results/real_genomes")
COLLECTION = "data/real/ecoli"
LABEL = "real E. coli"
SIMILARITY_GENOMES = 50
SIZES = [2, 4, 8, 16]
NUM_READS = 5000
ERROR_RATES = [0.0, 0.01, 0.02, 0.05]
HELD_OUT_GENOMES = 16
HELD_OUT_READS = 2000
HELD_OUT_ERROR_RATES = [0.0, 0.01]

# similarity.tsv has one row for each of these: (measure, the distance it is scored against)
COMPARISONS = [("bwt", "identity"), ("bwt", "content"), ("bwt", "debruijn"), ("debruijn", "identity"),
               ("debruijn", "content"), ("debruijn", "bwt"), ("content", "identity")]


# Run skani on every pair of genomes and save ani and the two aligned shares as reference.tsv.
def run_skani(skani):
    genomes = load_collection(COLLECTION)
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


# The two reference distance matrices of the first d genomes, as (identity, content).
def reference_distances(d):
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


#
# bwt.distances counts the runs of every pair in one pass over the BWT of the
# whole collection. That BWT is too big here, so every pair gets a BWT of its
# own instead, built in a separate process. The whole collection is encoded
# once (bwt.encode_text) and the text of a pair is cut out of it.

# The encoded text of only these genomes, both strands, cut from the text of
# the whole collection (sequence s is sym[starts[s]:ends[s]]). Returns
# (sym, sequence) as bwt.encode_text would for these genomes alone.
def pair_text(sym, starts, ends, genomes):
    pieces, labels = [], []
    for i, g in enumerate(genomes):
        for strand in range(2):
            s = 2 * g + strand
            pieces.append(sym[starts[s]:ends[s]])
            labels.append(np.full(ends[s] - starts[s], 2 * i + strand, dtype=np.uint8))
    return np.concatenate(pieces), np.concatenate(labels)


# One task (a, b, sym, sequence) per pair of genomes, and one per single genome (a == b) for the diagonal.
def pair_tasks(genomes):
    sym, _sequence = bwt.encode_text(genomes, True)
    ends = np.flatnonzero(sym == 0) + 1  # one past each terminator
    starts = np.concatenate([[0], ends[:-1]])
    for a in range(len(genomes)):
        for b in range(a, len(genomes)):
            yield (a, b) + pair_text(sym, starts, ends, [a] if a == b else [a, b])


# Runs in the BWT of genomes a and b alone (of genome a alone when a == b).
def count_pair(task):
    a, b, sym, sequence = task
    sa = bwt.suffix_array(sym, sequence)
    sa -= 1  # the character before each suffix; -1 wraps around to the last terminator
    return a, b, bwt.count_runs(sym[sa])


# The same matrix as bwt.distances, from a separate BWT for every pair, built in `workers` processes.
def bwt_distances_by_pair(genomes, workers):
    d = len(genomes)
    total = d * (d + 1) // 2
    runs = np.zeros((d, d), dtype=np.int64)
    tasks = pair_tasks(genomes)
    pool = multiprocessing.Pool(min(workers, total)) if workers > 1 else None
    results = map(count_pair, tasks) if pool is None else pool.imap_unordered(count_pair, tasks)
    for done, (a, b, r) in enumerate(results, 1):
        runs[a, b] = runs[b, a] = r
        if done % 20 == 0:
            print(f"  {done}/{total} BWTs", flush=True)
    if pool is not None:
        pool.terminate()
    return bwt.run_distance(runs)


# The graph distance matrix an earlier run saved in similarity_pairs.tsv. None if that table is
# missing, is not of d genomes, or has no graph distances.
def saved_graph_distances(d):
    if not (OUT / "similarity_pairs.tsv").exists():
        return None
    table = read_table(OUT / "similarity_pairs.tsv")
    if len(table) != d * (d - 1) // 2 or "debruijn" not in table or table["debruijn"].isna().any():
        return None
    distance = np.zeros((d, d))
    for row in table.itertuples():
        i, j = int(row.genome_a[1:]), int(row.genome_b[1:])
        distance[i, j] = distance[j, i] = row.debruijn
    return distance


def similarity(with_graph):
    d = SIMILARITY_GENOMES
    identity, content = reference_distances(d)
    genomes = load_collection(COLLECTION, d)
    targets = {"identity": identity, "content": content}
    seconds = {}
    if with_graph:
        start = time.perf_counter()
        targets["debruijn"] = debruijn.distances(debruijn.build_graph(genomes, K))
        seconds["debruijn"] = time.perf_counter() - start
    else:
        saved = saved_graph_distances(d)
        if saved is not None:
            targets["debruijn"] = saved
    start = time.perf_counter()
    targets["bwt"] = bwt_distances_by_pair(genomes, os.cpu_count())
    seconds["bwt"] = time.perf_counter() - start

    pairs = []
    for a in range(d):
        for b in range(a + 1, d):
            pairs.append({"genome_a": genome_name(a), "genome_b": genome_name(b),
                          "identity_distance": round(identity[a, b], 2), "content_distance": round(content[a, b], 2),
                          "bwt": float(targets["bwt"][a, b]),
                          "debruijn": float(targets["debruijn"][a, b]) if "debruijn" in targets else ""})

    # Without the graph, its own rows of an earlier run are kept as written.
    # They are still right, because the BWT distance does not change from run to run.
    kept = {}
    if not with_graph:
        for row in saved_rows(OUT / "similarity.tsv"):
            if row["measure"] == "debruijn":
                kept[row["against"]] = row
    rows = []
    for measure, against in COMPARISONS:
        if measure == "debruijn" and not with_graph:
            if against in kept:
                rows.append(kept[against])
            continue
        if against not in targets:
            continue
        correlation, nearest_right = agreement(targets[measure], targets[against])
        rows.append({"genomes": d, "pairs": len(pairs), "measure": measure, "against": against,
                     "spearman": round(correlation, 4), "nearest_right": nearest_right,
                     "seconds": round(seconds[measure], 1) if measure in seconds else ""})
        print(f"{measure:8s} against {against:8s}  Spearman {correlation:.3f}  nearest neighbour agrees for "
              f"{nearest_right}/{d}", flush=True)
    write_table(OUT / "similarity_pairs.tsv", pairs)
    write_table(OUT / "similarity.tsv", rows)


def reads(methods):
    table = OUT / "assignment.tsv"
    rows = [row for row in saved_rows(table) if row["method"] not in methods]  # keep the methods not run
    for size in SIZES:
        for row in assignment_rows(load_collection(COLLECTION, size), LABEL, ERROR_RATES, NUM_READS, methods):
            rows.append({"collection": LABEL, **row})
        write_table(table, rows)


def held_out(methods):
    d = HELD_OUT_GENOMES
    identity, _content = reference_distances(d)
    genomes = load_collection(COLLECTION, d)
    table = OUT / "held_out.tsv"
    rows = [row for row in saved_rows(table) if row["method"] not in methods]  # keep the methods not run
    for row in held_out_rows(genomes, identity, LABEL, HELD_OUT_ERROR_RATES, HELD_OUT_READS, methods):
        rows.append({"collection": LABEL, **row})
    write_table(table, rows)


def plot_similarity():
    pairs = read_table(OUT / "similarity_pairs.tsv")
    summary = read_table(OUT / "similarity.tsv")
    references = [("identity", "100 - identity of the aligned sequence (%)"),
                  ("content", "Sequence that does not align to the other genome (%)")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey="row")
    for row, method in enumerate(METHODS):
        for col, (against, xlabel) in enumerate(references):
            ax = axes[row][col]
            score = summary[(summary["measure"] == method) & (summary["against"] == against)]
            if len(score) == 0:  # the graph was never run
                ax.set_title(f"{NAMES[method]} distance: not computed", fontsize=10)
                continue
            ax.scatter(pairs[f"{against}_distance"], pairs[method], s=6, alpha=0.4, color=COLORS[method])
            ax.set_title(f"{NAMES[method]} distance: Spearman {score.iloc[0]['spearman']:.3f}", fontsize=10)
            ax.set_xlabel(xlabel)
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel("Distance by the measure")
    fig.suptitle(f"One point per pair of {summary['genomes'].iloc[0]} E. coli genomes, against skani")
    fig.tight_layout()
    fig.savefig(OUT / "similarity.png", dpi=200)
    plt.close(fig)
    print(f"wrote {OUT / 'similarity.png'}")


# Left column: 16 genomes, by error rate. Right column: reads with 1% errors, by number of genomes.
def plot_reads():
    table = read_table(OUT / "assignment.tsv")
    methods = [m for m in METHODS if (table["method"] == m).any()]
    views = [("error_rate", table[table["genomes"] == SIZES[-1]], f"{SIZES[-1]} genomes in the index",
              "Substitution errors per base in the reads", [f"{rate:.0%}" for rate in ERROR_RATES]),
             ("genomes", table[table["error_rate"] == 0.01], "Reads with 1% errors", "Genomes in the index", SIZES)]
    panels = []
    for along, view, subtitle, xlabel, ticks in views:
        lines = [(NAMES[m], COLORS[m], view[view["method"] == m].sort_values(along)) for m in methods]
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
        plot_groups(ax, table, column)
        ax.set_title(title, fontsize=10)
    fig.suptitle(f"Each of {HELD_OUT_GENOMES} E. coli genomes left out in turn; one point per genome, bar = mean")
    fig.tight_layout()
    fig.savefig(OUT / "held_out.png", dpi=200)
    plt.close(fig)
    print(f"wrote {OUT / 'held_out.png'}")


def plot():
    for table, draw in [("similarity.tsv", plot_similarity), ("assignment.tsv", plot_reads),
                        ("held_out.tsv", plot_held_out)]:
        if (OUT / table).exists():
            draw()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skani", help="path to the skani binary: make the reference table and stop")
    parser.add_argument("--only", choices=["similarity", "reads", "held_out"], help="run only this part")
    parser.add_argument("--graph", action="store_true",
                        help="also build the de Bruijn graph (about 15 GB for the 50 genomes)")
    parser.add_argument("--plot", action="store_true", help="only redraw the figures from the saved tables")
    args = parser.parse_args()
    if not Path(COLLECTION).exists():
        raise SystemExit(f"{COLLECTION} not found; see the top of pangenome/prepare_real_genomes.py")
    if args.skani:
        run_skani(args.skani)
    else:
        if not args.plot:
            if not args.graph:
                print("The de Bruijn graph is skipped: as a dictionary it needs about 15 GB for the 50 genomes.\n"
                      "Only the BWT runs. Give --graph on a machine with enough memory to run both.", flush=True)
            methods = METHODS if args.graph else ["bwt"]
            warm_up()
            if args.only in (None, "similarity"):
                similarity(args.graph)
            if args.only in (None, "reads"):
                reads(methods)
            if args.only in (None, "held_out"):
                held_out(methods)
        plot()
