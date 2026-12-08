"""ALF collections for the experiments.

Every experiment that needs simulated genomes asks for them here. A collection
is one ALF run (see alfsim/README.md), made once and kept under
data/alf_experiments/, so a rerun of an experiment reuses the same genomes.
ALF's files are read as ALF wrote them.

The genomes of one collection are the leaves of a random birth-death tree, so
pairs are at different distances. ALF has no model for unrelated genomes;
those are uniformly random sequences.
"""

from __future__ import annotations

import sys
from pathlib import Path

from alfsim.cli import main as alfsim_main
from alfsim.ingest import find_run, load_genomes, true_distances
from sequences.collection import read_genomes
from sequences.reference import DEFAULT_REFERENCE, load_reference
from sequences.seq import random_genomes

DATA = Path("data/alf_experiments")
REFERENCE = DEFAULT_REFERENCE
SEED = 447
CONTROL = "random control"  # in place of a collection directory: 16 unrelated random genomes of 100 kb


def collection_dir(length: int, species: int, divergence: float, seed: int) -> Path:
    return DATA / f"len{length}_n{species:03d}_d{divergence:g}_seed{seed}"


def alf_run(length: int, species: int, divergence: float, seed: int) -> Path:
    """The ALF run for these settings: the first ``length`` bases of E. coli
    K-12 evolved into ``species`` genomes, the deepest leaf ``divergence``
    substitutions per site from the root. Runs ALF if it is not there yet."""
    out = collection_dir(length, species, divergence, seed)
    run = find_run(out)
    if run is None:
        print(f"simulating {out} with ALF ...", file=sys.stderr, flush=True)
        alfsim_main(["genomes", "--reference", REFERENCE, "--ref-length", str(length), "--species", str(species),
                     "--divergence", f"{divergence:g}", "--seed", str(seed), "--out", str(out)])
        run = find_run(out)
    return run


def alf_genomes(length: int, species: int, divergence: float, seed: int) -> list[str]:
    return load_genomes(alf_run(length, species, divergence, seed))


def alf_truth(length: int, species: int, divergence: float, seed: int):
    """(true distance matrix, kind) for the same collection; see alfsim.ingest.true_distances."""
    return true_distances(alf_run(length, species, divergence, seed), species)


def reference_sequence() -> str:
    return load_reference(REFERENCE)[1]


def collection_genomes(collection: str, num_genomes: int | None = None) -> list[str]:
    """The first genomes of a collection directory, or of the random control."""
    if collection == CONTROL:
        return random_genomes(100_000, 16, SEED)[:num_genomes]
    return read_genomes(collection, num_genomes)


def sweep_genomes(reference: str, length: int, count: int, divergence: float | None, seed: int = SEED) -> list[str]:
    """Genomes for one point of a cost sweep.

    divergence 0     ``count`` identical copies of the reference prefix
    divergence None  unrelated random genomes
    otherwise        an ALF collection at that root-to-leaf divergence
    """
    if divergence is None:
        return random_genomes(length, count, seed)
    if divergence == 0:
        return [reference[:length]] * count
    return alf_genomes(length, count, divergence, seed)
