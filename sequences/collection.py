"""A genome collection on disk, whichever tool wrote it: its genomes, the true
distances between them when its simulator recorded them, and where results
computed from it go.

A collection is a directory: an ALF run (read as ALF wrote it), or one with
genomes.fasta as realdata and the old simulator write it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alfsim.ingest import find_run, load_genomes, run_info, true_distances

from .seq import read_fasta

TRUTH_KINDS = {
    "variants": "differing variants per reference base (old simulator)",
    "alignment": "differing columns per site in ALF's true alignments",
    "tree": "path length in ALF's species tree, substitutions per site",
}


def genome_name(i: int) -> str:
    return f"g{i:03d}"


@dataclass
class Collection:
    genomes: list[str]
    manifest: dict


def load_collection(directory: str | Path, num_genomes: int | None = None) -> Collection:
    """Load the first ``num_genomes`` genomes (default: all) of a collection.

    The directory holds ``genomes.fasta`` (written by realdata or by the old
    simulator) or is an ALF run, read as ALF wrote it (see :mod:`alfsim.ingest`).
    """
    directory = Path(directory)
    if not (directory / "genomes.fasta").exists():
        run = find_run(directory)
        if run is not None:
            genomes = load_genomes(run, num_genomes)
            return Collection(genomes, run_info(run))
    records = read_fasta(directory / "genomes.fasta")
    if num_genomes is not None:
        if num_genomes > len(records):
            raise ValueError(f"{directory} has only {len(records)} genomes, asked for {num_genomes}")
        records = records[:num_genomes]
    genomes = [seq for _, seq in records]
    mpath = directory / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    return Collection(genomes, manifest)


def read_genomes(collection: str, num_genomes: int | None) -> list[str]:
    """Read the first N genomes of a collection directory (genomes.fasta or
    an ALF run). Genome i is named g00i in the results; in an ALF run that is
    species SE00(i+1)."""
    genomes = load_collection(collection, num_genomes).genomes
    if len(genomes) < 2:
        raise SystemExit("need at least two genomes")
    return genomes


def output_dir(out: str | None, default_dir: str, collection: str, d: int) -> Path:
    if out:
        return Path(out)
    cdir = Path(collection)
    return Path(default_dir) / f"{cdir.parent.name}_{cdir.name}_n{d:03d}"


def load_truth(collection: str | Path, d: int) -> tuple[np.ndarray, str] | None:
    """True distance between every pair of the first d genomes, and its kind
    (a key of TRUTH_KINDS). None when the collection has no ground truth.

    An old-simulator collection has pairwise.tsv. An ALF run is read as ALF
    wrote it: its true alignments, or its species tree when it has none.
    """
    collection = Path(collection)
    if collection.name == "pairwise.tsv":
        collection = collection.parent
    table = collection / "pairwise.tsv"
    if table.exists():
        truth = np.full((d, d), np.nan)
        np.fill_diagonal(truth, 0.0)
        for line in table.read_text().splitlines()[1:]:
            a, b, *_, dist = line.split("\t")
            a, b = int(a[1:]), int(b[1:])
            if a < d and b < d:
                truth[a, b] = truth[b, a] = float(dist)
        return truth, "variants"
    run = find_run(collection) if collection.is_dir() else None
    if run is None:
        return None
    return true_distances(run, d)
