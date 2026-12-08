"""What the BWT and the de Bruijn graph share: scoring a similarity measure
against the true distances of a collection, and scoring read assignments
against the true genome sets of the reads."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from sequences.collection import TRUTH_KINDS, genome_name, load_truth


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation (ties share their average rank)."""
    return float(spearmanr(x, y).statistic)


def evaluate(distance: np.ndarray, collection: str | Path) -> dict | None:
    """Compare a matrix that grows with distance (lower = closer) with the
    true distance of every pair. None if the collection has no true distances.

    pairs     number of pairs compared
    truth     what the true distance is (a key of TRUTH_KINDS)
    spearman  rank correlation over all pairs
    nearest   genomes whose nearest neighbour by the measure is (one of) the
              truly nearest
    """
    d = len(distance)
    loaded = load_truth(collection, d)
    iu = np.triu_indices(d, 1)
    if loaded is None or len(iu[0]) < 2:
        return None
    truth, kind = loaded
    m = distance.astype(float)
    t = truth.copy()
    np.fill_diagonal(m, np.inf)
    np.fill_diagonal(t, np.inf)
    best = m.argmin(axis=1)
    nearest = int(sum(t[a, best[a]] <= t[a].min() * (1 + 1e-9) for a in range(d)))
    return {"pairs": len(iu[0]), "truth": kind, "spearman": spearman(distance[iu], truth[iu]), "nearest": nearest}


def report_agreement(measures: dict[str, np.ndarray], collection: str | Path) -> None:
    """Print how each named measure agrees with the true distances, if there are any."""
    for i, (name, distance) in enumerate(measures.items()):
        ev = evaluate(distance, collection)
        if ev is None:
            return
        if i == 0:
            print(f"true distance: {TRUTH_KINDS[ev['truth']]}", file=sys.stderr)
        print(f"against the true distances ({ev['pairs']} pairs), {name}: Spearman {ev['spearman']:.3f}, "
              f"nearest neighbour right for {ev['nearest']}/{len(distance)} genomes", file=sys.stderr)


def write_matrix(path: Path, matrix: np.ndarray) -> None:
    """A square matrix as a table with genome names along both sides."""
    names = [genome_name(i) for i in range(len(matrix))]
    with open(path, "w") as fh:
        fh.write("\t".join([""] + names) + "\n")
        for name, row in zip(names, matrix):
            fh.write("\t".join([name] + [f"{value:.6g}" for value in row]) + "\n")


def default_read_files(collection: str, d: int) -> list[Path]:
    """The sampled read sets for the first d genomes of a collection."""
    directory = Path(collection)
    for base in (directory, directory.parent):  # an ALF run's samples sit next to its alf/ directory
        found = sorted((base / f"n{d:03d}").glob("reads_*.fasta"))
        if found:
            return found
    return []


def read_truth(path: Path, d: int) -> dict[str, tuple[int, list[int]]] | None:
    """{read id: (source genome, genomes holding the error-free read)} from the
    reads' .tsv, or None if there is none or it has no truth columns."""
    if not path.exists():
        return None
    lines = path.read_text().splitlines()
    header = lines[0].split("\t")
    column = "source_in" if "source_in" in header else "present_in" if "present_in" in header else None
    if column is None:
        return None
    truth = {}
    for line in lines[1:]:
        row = dict(zip(header, line.split("\t")))
        members = [] if row[column] == "-" else [int(name[1:]) for name in row[column].split(",")]
        truth[row["read_id"]] = (int(row["genome"][1:]), [g for g in members if g < d])
    return truth


def score_reads(ids: list[str], assigned: list[list[int]], truth: dict[str, tuple[int, list[int]]]) -> dict:
    """Agreement between assigned and true genome sets. The true set of a read is
    the genomes that contain its error-free original.

    exact_set     reads whose assigned set equals the true set
    source_found  reads whose source genome is in the assigned set
    precision     assigned genomes that are true, averaged over assigned reads
    recall        true genomes that were assigned, averaged over reads
    """
    exact = found = scored = with_assignment = 0
    precision = recall = 0.0
    for read_id, got in zip(ids, assigned):
        if read_id not in truth:
            continue
        source, want = truth[read_id]
        scored += 1
        exact += got == want
        found += source in got
        shared = len(set(got) & set(want))
        if got:
            with_assignment += 1
            precision += shared / len(got)
        recall += shared / len(want) if want else float(not got)
    return {
        "reads": scored, "assigned": with_assignment, "exact_set": exact, "source_found": found,
        "precision": precision / with_assignment if with_assignment else 0.0,
        "recall": recall / scored if scored else 0.0,
    }


def report_reads(path: Path, ids: list[str], assigned: list[list[int]], d: int) -> dict | None:
    """Score the assignments of one read file against the .tsv beside it (as
    written by 'python -m alfsim samples' and 'python -m realdata samples'),
    print the result, and return it. None if there is no truth."""
    truth = read_truth(path.with_suffix(".tsv"), d)
    if truth is None:
        return None
    result = score_reads(ids, assigned, truth)
    n = max(result["reads"], 1)
    print(f"  against the true genome sets ({result['reads']} reads): exact set {result['exact_set'] / n:.1%}, "
          f"source found {result['source_found'] / n:.1%}, precision {result['precision']:.3f}, "
          f"recall {result['recall']:.3f}", file=sys.stderr)
    return result
