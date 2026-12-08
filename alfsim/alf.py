"""Install and run ALF, the Artificial Life Framework.

ALF (https://github.com/DessimozLab/ALF) evolves a root genome, an ordered set
of sequences ("loci"), along a species tree. It is written in the Darwin
language, and the stand-alone release bundles the Darwin interpreter for
Linux x86-64 and macOS x86-64 (the latter runs on Apple silicon via Rosetta).

Nothing here post-processes what ALF writes.
"""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import tarfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ALF_VERSION = "0.99"
ALF_URL = f"https://github.com/DessimozLab/ALF/releases/download/{ALF_VERSION}/ALF_standalone.tar.gz"
ALF_SHA256 = "c9fe4c787c1ee1f4211056cefa8a630e0912f7352c746ea067dedad5dd06d947"
DEFAULT_HOME = Path("alf_tools") / "ALF_standalone"
RUN_NAME = "alf"  # ALF writes everything to <out>/alf/
FINISHED = "simulation finished!"

NUCLEOTIDE_MODELS = {"HKY": 2, "F84": 2, "TN93": 3, "GTR": 6}  # name -> number of rate parameters
INDEL_MODELS = {"GEOM": 1, "ZIPF": 1, "NEGBIN": 2, "QG": 2}


class AlfError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# installation
# --------------------------------------------------------------------------

def alf_home(home: str | Path | None = None) -> Path:
    """Where ALF is installed: the argument, else $ALF_HOME, else alf_tools/."""
    return Path(home or os.environ.get("ALF_HOME") or DEFAULT_HOME)


def darwin_binary(home: Path) -> Path:
    """The Darwin interpreter for this machine.

    ALF's own bin/alfdarwin script refuses anything but x86-64. The macOS
    binary also runs on Apple silicon through Rosetta, so it is called directly.
    """
    system, machine = platform.system(), platform.machine()
    if system == "Linux" and machine == "x86_64":
        name = "alfdarwin.linux64"
    elif system == "Darwin" and machine in ("x86_64", "arm64"):
        name = "alfdarwin.mac64"
    else:
        raise AlfError(f"ALF ships no Darwin binary for {system} {machine}")
    binary = home / "bin" / name
    if not binary.exists():
        raise AlfError(f"{binary} not found; run: python -m alfsim install")
    return binary


def _safe_members(archive: tarfile.TarFile, dest: Path) -> list[tarfile.TarInfo]:
    """Regular files and directories that stay inside dest."""
    root = dest.resolve()
    members = []
    for member in archive.getmembers():
        target = (dest / member.name).resolve()
        if root != target and root not in target.parents:
            raise AlfError(f"archive member escapes the install directory: {member.name}")
        if member.isfile() or member.isdir():
            members.append(member)
    return members


def install(home: str | Path | None = None, force: bool = False) -> Path:
    """Download the pinned ALF release, check its checksum, and unpack it."""
    home = alf_home(home)
    if (home / "lib" / "simulator" / "evolstart.drw").exists() and not force:
        return home
    request = urllib.request.Request(ALF_URL, headers={"User-Agent": "alfsim-installer"})
    with urllib.request.urlopen(request, timeout=300) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != ALF_SHA256:
        raise AlfError(f"checksum mismatch for {ALF_URL}: got {digest}, expected {ALF_SHA256}")
    home.parent.mkdir(parents=True, exist_ok=True)
    archive_path = home.parent / "ALF_standalone.tar.gz"
    archive_path.write_bytes(data)
    with tarfile.open(archive_path) as archive:
        archive.extractall(home.parent, members=_safe_members(archive, home.parent))
    unpacked = home.parent / "ALF_standalone"
    if unpacked != home:
        unpacked.rename(home)
    archive_path.unlink()
    return home


# --------------------------------------------------------------------------
# root genome
# --------------------------------------------------------------------------

def split_loci(sequence: str, locus_length: int) -> list[tuple[int, str]]:
    """Cut a sequence into consecutive loci of locus_length bases.

    Returns (start, bases) pairs. Joined in order they give the sequence back.
    A final piece shorter than half a locus is added to the one before it.
    """
    if locus_length < 1:
        raise ValueError("locus_length must be positive")
    loci = [(i, sequence[i:i + locus_length]) for i in range(0, len(sequence), locus_length)]
    if len(loci) > 1 and len(loci[-1][1]) < locus_length / 2:
        start, last = loci[-2]
        loci[-2:] = [(start, last + loci[-1][1])]
    return loci


def locus_id(index: int, start: int, length: int) -> str:
    return f"L{index + 1:06d}_{start}_{start + length}"


def write_root_db(path: str | Path, loci: list[tuple[int, str]], code: str = "ROOTG") -> None:
    """Write the root genome as a Darwin database of nucleotide entries.

    Same records as ALF's ``bin/fasta2darwin -d`` (which cannot run on Apple
    silicon because its launcher script rejects the architecture).
    """
    with open(path, "w") as fh:
        fh.write(f"<5LETTERNAME>{code}</5LETTERNAME>\n<OS>Unknown</OS>\n<KINGDOM>Unknown</KINGDOM>\n")
        for index, (start, bases) in enumerate(loci):
            fh.write(f"<E><ID>{locus_id(index, start, len(bases))}</ID><SEQ>AAA</SEQ><DNA>{bases}</DNA></E>\n")


def base_frequencies(sequence: str) -> list[float]:
    """Frequencies of A, C, G, T, in ALF's order."""
    total = len(sequence) or 1
    return [round(sequence.count(base) / total, 6) for base in "ACGT"]


# --------------------------------------------------------------------------
# parameter file
# --------------------------------------------------------------------------

def _default_subst_params() -> list[float]:
    return [2.0, 1.0]  # HKY: transition rate, transversion rate


def _default_frequencies() -> list[float]:
    return [0.25, 0.25, 0.25, 0.25]


def _default_indel_params() -> list[float]:
    return [0.5]  # geometric lengths with mean 2


@dataclass
class AlfParams:
    """One ALF run. Distances and rates are in substitutions per site
    (``unitIsPam := false``), not ALF's default PAM units."""

    root_db: str                     # path to the Darwin database of the root genome
    species: int = 16                # leaves of the birth-death tree
    divergence: float = 0.01         # substitutions per site from the root to the deepest leaf
    seed: int = 0
    tree_file: str | None = None     # Newick or Darwin tree; replaces the random tree
    birth_rate: float = 0.01
    death_rate: float = 0.001
    ultrametric: bool = False        # False: branch lengths deviate, leaves sit at uneven depths
    subst_model: str = "HKY"
    subst_params: list[float] = field(default_factory=_default_subst_params)
    frequencies: list[float] = field(default_factory=_default_frequencies)
    indel_rate: float = 0.125        # insertions (and, separately, deletions) per substitution
    indel_model: str = "GEOM"
    indel_params: list[float] = field(default_factory=_default_indel_params)
    max_indel: int = 10
    duplication_rate: float = 0.0    # locus-level events, per locus per unit of tree distance
    loss_rate: float = 0.0
    lgt_rate: float = 0.0
    inversion_rate: float = 0.0
    translocation_rate: float = 0.0
    outputs: tuple[str, ...] = ("Fasta", "Newick", "MSA")

    def __post_init__(self) -> None:
        if self.subst_model not in NUCLEOTIDE_MODELS:
            raise ValueError(f"unknown nucleotide model {self.subst_model}; choose from {sorted(NUCLEOTIDE_MODELS)}")
        if len(self.subst_params) != NUCLEOTIDE_MODELS[self.subst_model]:
            raise ValueError(f"{self.subst_model} takes {NUCLEOTIDE_MODELS[self.subst_model]} rate parameters")
        if self.indel_model not in INDEL_MODELS:
            raise ValueError(f"unknown indel model {self.indel_model}; choose from {sorted(INDEL_MODELS)}")
        if len(self.indel_params) != INDEL_MODELS[self.indel_model]:
            raise ValueError(f"{self.indel_model} takes {INDEL_MODELS[self.indel_model]} parameters")
        if len(self.frequencies) != 4 or abs(sum(self.frequencies) - 1) > 1e-3:
            raise ValueError("frequencies must be four values (A, C, G, T) that sum to 1")
        if self.tree_file is None and self.species < 2:
            raise ValueError("need at least two species")
        if self.divergence <= 0:
            raise ValueError("divergence must be positive")
        for path in (self.root_db, self.tree_file):
            if path and "'" in path:
                raise ValueError(f"ALF cannot read a path that contains a quote: {path}")


def _numbers(values: list[float]) -> str:
    return "[" + ", ".join(f"{v:.10g}" for v in values) + "]"


def render_params(p: AlfParams) -> str:
    """The parameter file ALF reads (Darwin syntax)."""
    if p.indel_rate > 0:
        indel = f"IndelModel({p.indel_rate:.10g}, '{p.indel_model}', {_numbers(p.indel_params)}, {p.max_indel})"
    else:
        indel = "IndelModel(0)"
    if p.tree_file:
        tree = [
            "treeType := 'Custom':",
            f"treeFile := '{p.tree_file}':",
            "scaleTree := false:",
        ]
    else:
        tree = [
            "treeType := 'BDTree':",
            f"NSpecies := {p.species}:",
            f"birthRate := {p.birth_rate:.10g}:",
            f"deathRate := {p.death_rate:.10g}:",
            f"ultrametric := {'true' if p.ultrametric else 'false'}:",
            f"mutRate := {p.divergence:.10g}:",
            "scaleTree := true:",
        ]
    outputs = ", ".join(f"'{name}'" for name in p.outputs)
    lines = [
        "# Written by alfsim (python -m alfsim). Parameters for ALF, https://github.com/DessimozLab/ALF",
        f"SetRand({p.seed}):",
        "",
        "# root genome: nucleotide loci of a real sequence",
        f"realorganism := '{p.root_db}':",
        "",
        "# one sequence type: neutral DNA, substitutions and indels, no rate variation among sites",
        f"substModels := [SubstitutionModel('{p.subst_model}', {_numbers(p.subst_params)}, "
        f"{_numbers(p.frequencies)}, true)]:",
        f"indelModels := [{indel}]:",
        "rateVarModels := [RateVarModel()]:",
        "seqTypes := [[1, 1, 1, 'dna']]:",
        "seqTypeAssignments := [1]:",
        "modelSwitchS := [[1]]:",
        "modelSwitchD := [[1]]:",
        "amongGeneDistr := 'None':",
        "",
        "# species tree; branch lengths and rates in substitutions per site",
        "unitIsPam := false:",
        *tree,
        "",
        "# locus-level events",
        f"geneDuplRate := {p.duplication_rate:.10g}:",
        "transDupl := 0.5:",
        "numberDupl := 5:",
        f"geneLossRate := {p.loss_rate:.10g}:",
        "numberLoss := 5:",
        f"lgtRate := {p.lgt_rate:.10g}:",
        "orthRep := 0:",
        "lgtGRate := 0:",
        "lgtGSize := 10:",
        f"invers := {p.inversion_rate:.10g}:",
        "invSize := 5:",
        f"transloc := {p.translocation_rate:.10g}:",
        "transSize := 5:",
        "invtrans := 0:",
        "fissionRate := 0:",
        "fusionRate := 0:",
        "",
        f"mname := '{RUN_NAME}':",
        f"simOutput := {{{outputs}, NULL}}:",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# running
# --------------------------------------------------------------------------

# Darwin recurses deeply and crashes on the default stack, so ALF's launcher
# raises the limit first: ``ulimit -s hard`` on macOS, ``unlimited`` on Linux.
# (resource.setrlimit cannot raise the stack limit on macOS, hence the shell.)
_LAUNCH = 'ulimit -s "$1" 2>/dev/null || ulimit -s hard; shift; exec "$@"'


def launch_command(binary: Path, lib: Path) -> list[str]:
    limit = "unlimited" if platform.system() == "Linux" else "hard"
    return ["/bin/sh", "-c", _LAUNCH, "sh", limit, str(binary), "-l", str(lib)]


def run_alf(params_file: Path, out: Path, home: str | Path | None = None) -> Path:
    """Run ALF with params_file. Output goes to <out>/alf/, the log to <out>/alf.log."""
    home = alf_home(home).resolve()
    binary = darwin_binary(home)
    out = out.resolve()
    run_dir = out / RUN_NAME
    if run_dir.exists():
        raise AlfError(f"{run_dir} already exists; choose another --out or remove it first")
    for path in (params_file.resolve(), out):
        if "'" in str(path):
            raise AlfError(f"ALF cannot read a path that contains a quote: {path}")
    program = (
        f"paramfile := '{params_file.resolve()}': wdir := '{out}': "
        "ReadProgram(libname.'/simulator/evolstart.drw'): done:\n"
    )
    log_path = out / "alf.log"
    with open(log_path, "w") as log:
        result = subprocess.run(
            launch_command(binary, home / "lib"), input=program, text=True, stdout=log,
            stderr=subprocess.STDOUT, cwd=out,
        )
    if result.returncode != 0 or FINISHED not in log_path.read_text(errors="replace"):
        raise AlfError(f"ALF did not finish (exit status {result.returncode}); see {log_path}")
    return run_dir
