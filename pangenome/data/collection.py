"""A genome collection: its genomes and, for an ALF run, the true distances
between them.

On disk a collection is a directory in one of two layouts:

    genomes.fasta   one FASTA file (written by python -m realdata)
    an ALF run      read exactly as ALF wrote it (python -m alfsim), see alf_run.py
"""

from pathlib import Path

from . import alf_run
from .seq import read_fasta


def genome_name(i):
    return f"g{i:03d}"


def load_collection(directory, num_genomes=None):
    """The first num_genomes genomes (default: all) of a collection directory, as strings."""
    directory = Path(directory)
    if (directory / "genomes.fasta").exists():
        records = read_fasta(directory / "genomes.fasta")
        if num_genomes is not None and num_genomes > len(records):
            raise ValueError(f"{directory} has only {len(records)} genomes, asked for {num_genomes}")
        return [seq for _, seq in records[:num_genomes]]
    run = alf_run.find_run(directory)
    if run is not None:
        return alf_run.load_genomes(run, num_genomes)
    raise FileNotFoundError(f"{directory} is not a collection: no genomes.fasta and not an ALF run")


def read_genomes(collection, num_genomes):
    """load_collection, insisting on at least two genomes. Genome i is
    named g00i in the results; in an ALF run that is species SE00(i+1)."""
    genomes = load_collection(collection, num_genomes)
    if len(genomes) < 2:
        raise SystemExit("need at least two genomes")
    return genomes


def load_truth(collection, d):
    """True distance between every pair of the first d genomes. None when the
    collection has no ground truth, which is every collection that is not an ALF run."""
    run = alf_run.find_run(collection)
    return None if run is None else alf_run.true_distances(run, d)
