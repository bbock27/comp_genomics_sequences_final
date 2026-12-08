"""Read an ALF run as ALF wrote it: genomes and true pairwise distances.

Nothing here writes or converts files. A run is the directory ALF created
(``data/alf/d0.01/alf``); the directory that ``python -m alfsim genomes``
wrote around it (``data/alf/d0.01``) is accepted everywhere too.

Genomes are numbered in ALF's species order: genome 0 is species ``SE001``.

Genomes
    ``DB/SE001_dna.fa`` has one record per locus. A genome is those records
    joined in file order, which is the order of the loci on the chromosome.

True distances, two kinds (both in differences per site)
    alignment  realised distance, counted on ALF's true alignments
               (``MSA/MSA_<locus>_dna.fa``): columns where the two genomes
               differ (a mismatch, or a base against a gap) divided by the
               columns where at least one of them has a base.
    tree       expected distance: the path length between the two leaves of
               ``RealTree.nwk``. ALF writes branch lengths in PAM units, so
               they are divided by 100 to give substitutions per site. Indels
               are not part of it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from Bio import AlignIO, Phylo

from sequences.seq import read_fasta

RUN_NAME = "alf"
_SPECIES_FILE = re.compile(r"^SE(\d+)_dna\.fa$")
_MSA_ROW = re.compile(r"^S(\d+)/")
PAM_PER_SITE = 100.0  # ALF branch lengths are in PAM: substitutions per 100 sites


# --------------------------------------------------------------------------
# locating a run
# --------------------------------------------------------------------------

def find_run(directory: str | Path) -> Path | None:
    """The ALF run in ``directory``: the directory itself or its ``alf/``
    subdirectory, whichever holds ``DB/SE###_dna.fa``. None if neither does."""
    directory = Path(directory)
    for candidate in (directory, directory / RUN_NAME):
        db = candidate / "DB"
        if db.is_dir() and any(_SPECIES_FILE.match(p.name) for p in db.iterdir()):
            return candidate
    return None


def species_files(run: Path) -> list[Path]:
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


def run_info(run: Path) -> dict:
    """``run.json`` written next to the run by alfsim, or {} for a bare ALF run."""
    path = run.parent / "run.json"
    return json.loads(path.read_text()) if run.name == RUN_NAME and path.exists() else {}


# --------------------------------------------------------------------------
# genomes
# --------------------------------------------------------------------------

def load_genomes(run: Path, num_genomes: int | None = None) -> list[str]:
    """One string per genome: the locus records of each species file, joined."""
    files = species_files(run)
    if num_genomes is not None:
        if num_genomes > len(files):
            raise ValueError(f"{run} has only {len(files)} genomes, asked for {num_genomes}")
        files = files[:num_genomes]
    return ["".join(seq for _, seq in read_fasta(path)) for path in files]


# --------------------------------------------------------------------------
# true distances from the species tree
# --------------------------------------------------------------------------

def read_tree(path: str | Path):
    """A Newick file as a Bio.Phylo tree."""
    return Phylo.read(path if hasattr(path, "read") else str(path), "newick")


def leaf_distances(tree, names: list[str]) -> list[list[float]]:
    """Path length between every two of the named leaves, in the tree's own units."""
    leaves = {leaf.name: leaf for leaf in tree.get_terminals()}
    for name in names:
        if name not in leaves:
            raise ValueError(f"the tree has no leaf {name}")
    d = len(names)
    matrix = [[0.0] * d for _ in range(d)]
    for a in range(d):
        for b in range(a + 1, d):
            matrix[a][b] = matrix[b][a] = float(tree.distance(leaves[names[a]], leaves[names[b]]))
    return matrix


def tree_distances(run: Path, d: int) -> list[list[float]]:
    """Expected substitutions per site between the first d genomes."""
    path = run / "RealTree.nwk"
    names = [f"SE{i + 1:03d}" for i in range(d)]
    try:
        matrix = leaf_distances(read_tree(path), names)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None
    return [[value / PAM_PER_SITE for value in row] for row in matrix]


# --------------------------------------------------------------------------
# true distances from the alignments
# --------------------------------------------------------------------------

def alignment_files(run: Path) -> list[Path]:
    msa = run / "MSA"
    return sorted(msa.glob("MSA_*_dna.fa")) if msa.is_dir() else []


def alignment_counts(run: Path, d: int):
    """(differing columns, compared columns, loci used) for every pair of the
    first d genomes, as d x d integer arrays.

    A locus counts for a pair only when each of the two genomes has exactly
    one row in its alignment. With duplication, loss, or transfer turned on,
    other loci have no single true alignment for the pair and are left out.
    """
    import numpy as np

    differing = np.zeros((d, d), dtype=np.int64)
    compared = np.zeros((d, d), dtype=np.int64)
    used = np.zeros((d, d), dtype=np.int64)
    gap = ord("-")
    for path in alignment_files(run):
        rows: dict[int, list[str]] = {}
        for record in AlignIO.read(str(path), "fasta"):  # aligned FASTA; rows of unequal length are refused
            match = _MSA_ROW.match(record.id)
            if match and int(match.group(1)) <= d:
                rows.setdefault(int(match.group(1)) - 1, []).append(str(record.seq))
        single = sorted(g for g, seqs in rows.items() if len(seqs) == 1)
        if len(single) < 2:
            continue
        block = np.frombuffer("".join(rows[g][0] for g in single).encode("ascii"), dtype=np.uint8)
        block = block.reshape(len(single), -1)
        has_base = block != gap
        index = np.array(single)
        for k, g in enumerate(single):
            differing[g, index] += (block != block[k]).sum(axis=1)
            compared[g, index] += (has_base | has_base[k]).sum(axis=1)
            used[g, index] += 1
    for matrix in (differing, compared, used):
        np.fill_diagonal(matrix, 0)
    return differing, compared, used


def alignment_distances(run: Path, d: int):
    """Realised differences per site between the first d genomes (numpy array).
    A pair with no usable locus gets NaN."""
    import numpy as np

    differing, compared, _ = alignment_counts(run, d)
    with np.errstate(invalid="ignore", divide="ignore"):
        matrix = np.where(compared > 0, differing / np.maximum(compared, 1), np.nan)
    np.fill_diagonal(matrix, 0.0)
    return matrix


def true_distances(run: Path, d: int, kind: str = "auto"):
    """(d x d numpy array, kind used). ``auto`` takes the alignments when the
    run has them for every pair and the tree otherwise."""
    import numpy as np

    if kind not in ("auto", "alignment", "tree"):
        raise ValueError(f"unknown kind of true distance: {kind}")
    if kind in ("auto", "alignment") and alignment_files(run):
        matrix = alignment_distances(run, d)
        if kind == "alignment" or not np.isnan(matrix).any():
            return matrix, "alignment"
    elif kind == "alignment":
        raise ValueError(f"{run} has no MSA/ directory; run ALF with the MSA output or use the tree")
    return np.array(tree_distances(run, d)), "tree"
