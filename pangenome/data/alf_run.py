"""Read an ALF run as ALF wrote it: genomes and true pairwise distances.

Nothing here writes or converts files. A run is the directory ALF created
(``data/alf/d0.01/alf``); the directory that ``python -m alfsim``
wrote around it (``data/alf/d0.01``) is accepted everywhere too.

Genomes are numbered in ALF's species order: genome 0 is species ``SE001``.

Genomes
    ``DB/SE001_dna.fa`` has one record per locus. A genome is those records
    joined in file order, which is the order of the loci on the chromosome.

True distances
    counted on ALF's true alignments (``MSA/MSA_<locus>_dna.fa``): columns
    where the two genomes differ (a mismatch, or a base against a gap) divided
    by the columns where at least one of them has a base.
"""

import re
from pathlib import Path

from Bio import AlignIO

from .seq import read_fasta

RUN_NAME = "alf"
_SPECIES_FILE = re.compile(r"^SE(\d+)_dna\.fa$")
_MSA_ROW = re.compile(r"^S(\d+)/")


# --------------------------------------------------------------------------
# locating a run
# --------------------------------------------------------------------------

def find_run(directory):
    """The ALF run in ``directory``: the directory itself or its ``alf/``
    subdirectory, whichever holds ``DB/SE###_dna.fa``. None if neither does."""
    directory = Path(directory)
    for candidate in (directory, directory / RUN_NAME):
        db = candidate / "DB"
        if db.is_dir() and any(_SPECIES_FILE.match(p.name) for p in db.iterdir()):
            return candidate
    return None


def species_files(run):
    """``DB/SE###_dna.fa`` in species order."""
    numbered = []
    for path in (run / "DB").iterdir():
        match = _SPECIES_FILE.match(path.name)
        if match:
            numbered.append((int(match.group(1)), path))
    numbered.sort()
    if [number for number, _ in numbered] != list(range(1, len(numbered) + 1)):
        raise ValueError(f"{run / 'DB'}: species files are not numbered SE001 ... SE{len(numbered):03d}")
    return [path for _, path in numbered]


# --------------------------------------------------------------------------
# genomes
# --------------------------------------------------------------------------

def load_genomes(run, num_genomes=None):
    """One string per genome: the locus records of each species file, joined."""
    files = species_files(run)
    if num_genomes is not None:
        if num_genomes > len(files):
            raise ValueError(f"{run} has only {len(files)} genomes, asked for {num_genomes}")
        files = files[:num_genomes]
    return ["".join(seq for _, seq in read_fasta(path)) for path in files]


# --------------------------------------------------------------------------
# true distances
# --------------------------------------------------------------------------

def true_distances(run, d):
    """Differences per aligned site between every two of the first d genomes
    (d x d numpy array), counted on ALF's true alignments."""
    import numpy as np

    differing = np.zeros((d, d), dtype=np.int64)
    compared = np.zeros((d, d), dtype=np.int64)
    gap = ord("-")
    for path in sorted((run / "MSA").glob("MSA_*_dna.fa")):
        rows = {}
        for record in AlignIO.read(str(path), "fasta"):  # aligned FASTA; rows of unequal length are refused
            genome = int(_MSA_ROW.match(record.id).group(1)) - 1
            if genome < d:
                rows[genome] = str(record.seq)
        block = np.frombuffer("".join(rows[g] for g in range(d)).encode("ascii"), dtype=np.uint8).reshape(d, -1)
        has_base = block != gap
        for g in range(d):
            differing[g] += (block != block[g]).sum(axis=1)
            compared[g] += (has_base | has_base[g]).sum(axis=1)
    return differing / np.maximum(compared, 1)
