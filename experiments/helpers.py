"""Code shared by the experiments: building the two indexes, sampling reads,
the read assignment and held-out experiments, tables, time and memory, and ALF
genomes of any size."""

import os
import resource
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

from alfsim.cli import make_genomes
from pangenome.scoring import score_reads, spearman
from pangenome.data.collection import genome_name
from pangenome.data.reads import cut_reads, sample_read_set
from pangenome.data.seq import rng_for
from pangenome.data.alf_run import find_run
from pangenome.bwt.fm_index import DEFAULT_MIN_LENGTH
from pangenome.bwt.fm_index import RunLengthBwtIndex
from pangenome.debruijn import DEFAULT_K
from pangenome.debruijn.index import DebruijnIndex

SEED = 447
READ_LENGTH = 150
MIN_LENGTH = DEFAULT_MIN_LENGTH  # shortest exactly matching piece of a read the BWT index uses
K = DEFAULT_K

METHODS = ["bwt", "debruijn"]
NAMES = {"bwt": "BWT", "debruijn": f"de Bruijn graph (k = {K})"}
COLORS = {"bwt": "tab:blue", "debruijn": "tab:green"}

# The standard ALF collections, 16 genomes each, as scale -> {label: directory}.
# small is the first 100 kb of E. coli K-12 (python -m alfsim --small),
# full is all 4.6 Mb (python -m alfsim).
COLLECTIONS = {
    "small": {"0.1% divergence": "data/alf_small/d0.001", "1% divergence": "data/alf_small/d0.01"},
    "full": {"0.1% divergence": "data/alf/d0.001", "1% divergence": "data/alf/d0.01"},
}


# ---------------------------------------------------------------- the two indexes

def build_index(method, genomes):
    """Build one method's index on the genomes and their reverse complements.
    "bwt" is the run-length BWT index, "debruijn" the colored de
    Bruijn graph. Both have assign(reads) and distances()."""
    if method == "bwt":
        return RunLengthBwtIndex.build(genomes)
    return DebruijnIndex.build(genomes, True, K)


def warm_up():
    """Use both indexes on a tiny input so numba compiles before anything is timed."""
    tiny = ["ACGTACGTTGCA" * 4, "ACGTTCGTTGCA" * 4]
    for method in METHODS:
        index = build_index(method, tiny)
        index.assign(tiny)
        index.distances()


# ---------------------------------------------------------------- tables

def write_table(path, rows):
    """Write a list of dictionaries as a tab-separated table."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def read_table(path):
    return pd.read_csv(path, sep="\t")


def saved_rows(path):
    """The rows of a saved table as strings, exactly as written. [] if there is
    no table. Used to keep the rows of the other scale when only the small or
    only the full collections are rerun."""
    if not Path(path).exists():
        return []
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False).to_dict("records")


# ---------------------------------------------------------------- reads

def sample_reads(genomes, error_rate, label, num):
    """num reads of 150 bases from uniformly chosen positions of the genomes,
    either strand, with substitution errors. Returns a ReadSet, which has the
    true set of every read (the genomes that contain its error-free original).
    The same label, number of genomes and error rate give the same reads."""
    rng = rng_for(SEED, "read_assignment", label, len(genomes), error_rate)
    return sample_read_set(genomes, rng, num, READ_LENGTH, error_rate)


def reads_of_genome(genome, error_rate, label, num):
    """The same kind of reads from one genome. Returns only the sequences."""
    rng = rng_for(SEED, "held_out_reads", label, error_rate)
    return cut_reads([genome], rng, num, READ_LENGTH, error_rate)[0]


# ---------------------------------------------------------------- the read-assignment figure

SCORES = [("exact_set", "Assigned set equals the true set"),
          ("source_found", "Assigned set includes the source genome")]


def plot_scores(path, panels, title=None):
    """A 2 x 2 figure with one row per score and one column per panel.
    A panel is (subtitle, x label, tick labels, lines). A line is
    (label, color, table rows in x order). With color None matplotlib picks
    the next default color."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey="row")
    for row, (score, heading) in enumerate(SCORES):
        for col, (subtitle, xlabel, ticks, lines) in enumerate(panels):
            ax = axes[row][col]
            for label, color, points in lines:
                ax.plot(range(len(points)), points[score] * 100, marker="o", color=color, label=label)
            ax.set_xticks(range(len(ticks)), ticks)
            ax.set_title(f"{heading}\n{subtitle}", fontsize=10)
            ax.grid(alpha=0.3)
            if row == 1:
                ax.set_xlabel(xlabel)
            if col == 0:
                ax.set_ylabel("Reads (%)")
    axes[0][0].legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"wrote {path}")


# ---------------------------------------------------------------- read assignment

def assignment_rows(genomes, label, error_rates, num_reads):
    """Read assignment on one set of genomes. Both indexes get the same reads.
    One row per method and error rate.

    mean_true_set  mean number of genomes in the true set of a read
    exact_set      share of reads whose assigned set equals the true set
    source_found   share of reads whose assigned set includes their source genome
    precision      assigned genomes that are true, averaged over assigned reads
    recall         true genomes that were assigned, averaged over reads
    unassigned     reads assigned to no genome
    build_seconds  building the index, timed once per method
    assign_seconds assigning the reads of one error rate
    """
    rows = []
    for method in METHODS:
        start = time.perf_counter()
        index = build_index(method, genomes)
        build_seconds = time.perf_counter() - start
        for error_rate in error_rates:
            reads = sample_reads(genomes, error_rate, label, num_reads)
            start = time.perf_counter()
            assigned = index.assign(reads.sequences)
            assign_seconds = time.perf_counter() - start
            score = score_reads(reads.ids, assigned, reads.truth)
            true_set_sizes = [len(true_set) for _source, true_set in reads.truth.values()]
            row = {"method": method, "genomes": len(genomes), "bases": sum(len(g) for g in genomes),
                   "error_rate": error_rate, "reads": num_reads,
                   "mean_true_set": round(float(np.mean(true_set_sizes)), 3),
                   "exact_set": round(score["exact_set"] / num_reads, 4),
                   "source_found": round(score["source_found"] / num_reads, 4),
                   "precision": round(score["precision"], 4), "recall": round(score["recall"], 4),
                   "unassigned": num_reads - score["assigned"],
                   "build_seconds": round(build_seconds, 2), "assign_seconds": round(assign_seconds, 3)}
            print(f"{label}  {method:8s} {len(genomes):2d} genomes  errors {error_rate:.0%}  exact set "
                  f"{row['exact_set']}  source found {row['source_found']}", flush=True)
            rows.append(row)
        del index
    return rows


# ---------------------------------------------------------------- a genome that is not in the index

def score_held_out(assigned, distance):
    """Scores for one genome left out of the index. assigned[r] is the list of
    indexed genomes read r went to, distance[i] the reference distance from
    the genome left out to indexed genome i.

    A read counts 1 for the genome it is assigned to, split evenly when it is
    assigned to several. That gives every indexed genome a share of the reads.

    nearest              the indexed genomes at the smallest distance
    top, top_is_nearest  the genome with the largest share, and whether it is a nearest one
    spearman             rank correlation between shares and distances, sign flipped
                         so 1 means reads go to genomes in order of closeness
    reads_with_nearest   share of reads whose assigned set includes a nearest genome
    mean_set_size        genomes per assigned read
    unassigned           reads assigned to no genome
    """
    nearest = set(np.nonzero(distance <= distance.min() * (1 + 1e-9))[0].tolist())
    share = np.zeros(len(distance))
    with_nearest = 0
    total_size = 0
    assigned_reads = 0
    for genomes in assigned:
        if not genomes:
            continue
        assigned_reads += 1
        total_size += len(genomes)
        if nearest & set(genomes):
            with_nearest += 1
        share[genomes] += 1 / len(genomes)
    top = int(share.argmax())
    if share.max() == share.min() or distance.max() == distance.min():
        correlation = 0.0  # nothing to rank
    else:
        correlation = -spearman(share, distance)
    return {"nearest": sorted(nearest), "top": top, "top_is_nearest": bool(share[top] > 0 and top in nearest),
            "spearman": correlation, "reads_with_nearest": with_nearest / len(assigned),
            "mean_set_size": total_size / max(assigned_reads, 1), "unassigned": len(assigned) - assigned_reads}


def held_out_rows(genomes, distance, label, error_rates, num_reads):
    """Leave each genome out in turn, index the others, and assign reads of the
    one left out to them. distance is the reference distance matrix of all the
    genomes. One row per genome left out, method and error rate, with the
    scores of score_held_out."""
    rows = []
    for held_out in range(len(genomes)):
        others = [g for g in range(len(genomes)) if g != held_out]
        name = genome_name(held_out)
        for method in METHODS:
            index = build_index(method, [genomes[g] for g in others])
            for error_rate in error_rates:
                reads = reads_of_genome(genomes[held_out], error_rate, f"{label}/{name}", num_reads)
                score = score_held_out(index.assign(reads), distance[held_out, others])
                row = {"method": method, "error_rate": error_rate, "held_out": name,
                       "nearest": ",".join(genome_name(others[i]) for i in score["nearest"]),
                       "top_assigned": genome_name(others[score["top"]]),
                       "top_is_nearest": int(score["top_is_nearest"]),
                       "spearman": round(score["spearman"], 4),
                       "reads_with_nearest": round(score["reads_with_nearest"], 4),
                       "mean_set_size": round(score["mean_set_size"], 3),
                       "unassigned": score["unassigned"], "reads": num_reads}
                print(f"{label}  {method:8s} without {name}  errors {error_rate:.0%}  top {row['top_assigned']}  "
                      f"Spearman {row['spearman']}  reads with nearest {row['reads_with_nearest']}", flush=True)
                rows.append(row)
            del index
    return rows


# ---------------------------------------------------------------- time and memory

def time_and_memory(function, genomes):
    """Run function(genomes) twice: once for the time, then once under
    tracemalloc for the peak memory it allocates. tracemalloc slows the run
    down, so the second run is not timed. Returns (seconds, peak bytes)."""
    start = time.perf_counter()
    function(genomes)
    seconds = time.perf_counter() - start
    tracemalloc.start()
    function(genomes)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return seconds, peak


def to_bytes(maxrss):
    """ru_maxrss in bytes. macOS reports bytes, Linux kilobytes."""
    return maxrss if sys.platform == "darwin" else maxrss * 1024


def peak_memory():
    """Peak resident memory of this process so far, in bytes."""
    return to_bytes(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run_program(command, stdout=None):
    """Run a command. Returns (seconds, peak resident memory in bytes)."""
    start = time.perf_counter()
    process = subprocess.Popen(command, stdout=stdout, stderr=subprocess.DEVNULL)
    _pid, status, usage = os.wait4(process.pid, 0)
    seconds = time.perf_counter() - start
    if status != 0:
        raise SystemExit(f"failed: {' '.join(command)}")
    return seconds, to_bytes(usage.ru_maxrss)


# ---------------------------------------------------------------- ALF genomes of any size

def alf_run(length, species, divergence, seed=SEED):
    """The directory of an ALF run. The first length bases of E. coli K-12 are
    evolved into species genomes on a random tree whose deepest leaf is
    divergence substitutions per site from the root. The run is simulated the
    first time it is asked for and kept under data/alf_experiments/."""
    out = Path("data/alf_experiments") / f"len{length}_n{species:03d}_d{divergence:g}_seed{seed}"
    if find_run(out) is None:
        print(f"simulating {out} with ALF ...", flush=True)
        make_genomes(length, species, divergence, seed, out)
    return find_run(out)
