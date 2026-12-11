"""Simulate the genome collections with ALF (https://github.com/DessimozLab/ALF).

    python pangenome/make_alf_genomes.py --small     # first 100 kb, written to data/alf_small (15 s)
    python pangenome/make_alf_genomes.py             # whole reference, written to data/alf (5 minutes per divergence)
    python pangenome/make_alf_genomes.py --divergence 0.001 0.01 0.05

Each divergence gives 16 related genomes in data/alf/d<divergence> (or
data/alf_small/d<divergence>).

Model: HKY substitutions (transitions twice as fast as transversions), 0.125
insertions and 0.125 deletions per substitution (at most 10 bases), a random
birth-death tree whose deepest leaf is `divergence` substitutions per site
from the root, and loci of 5000 bases with no duplication, loss, transfer or
rearrangement.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from data import clean, read_fasta, write_fasta

ALF_VERSION = "0.99"
ALF_URL = f"https://github.com/DessimozLab/ALF/releases/download/{ALF_VERSION}/ALF_standalone.tar.gz"
ALF_HOME = Path(__file__).resolve().parent.parent / "alf_tools" / "ALF_standalone"
RUN_NAME = "alf"  # ALF writes everything to OUT/alf/
FINISHED = "simulation finished!"

REFERENCE = "data/reference/ecoli_k12_mg1655.fasta"
LOCUS_LENGTH = 5000
DOWNLOAD = "the download commands are at the top of pangenome/make_alf_genomes.py"

# The parameter file ALF reads (Darwin syntax). Distances and rates are in
# substitutions per site (unitIsPam := false), not ALF's default PAM units.
PARAMETERS = """\
# Written by pangenome/make_alf_genomes.py. Parameters for ALF, https://github.com/DessimozLab/ALF
SetRand({seed}):

# root genome: nucleotide loci of a real sequence
realorganism := '{root_db}':

# one sequence type: neutral DNA, substitutions and indels, no rate variation among sites
substModels := [SubstitutionModel('HKY', [2, 1], {frequencies}, true)]:
indelModels := [IndelModel(0.125, 'GEOM', [0.5], 10)]:
rateVarModels := [RateVarModel()]:
seqTypes := [[1, 1, 1, 'dna']]:
seqTypeAssignments := [1]:
modelSwitchS := [[1]]:
modelSwitchD := [[1]]:
amongGeneDistr := 'None':

# species tree; branch lengths and rates in substitutions per site
unitIsPam := false:
treeType := 'BDTree':
NSpecies := {species}:
birthRate := 0.01:
deathRate := 0.001:
ultrametric := false:
mutRate := {divergence}:
scaleTree := true:

# locus-level events
geneDuplRate := 0:
transDupl := 0.5:
numberDupl := 5:
geneLossRate := 0:
numberLoss := 5:
lgtRate := 0:
orthRep := 0:
lgtGRate := 0:
lgtGSize := 10:
invers := 0:
invSize := 5:
transloc := 0:
transSize := 5:
invtrans := 0:
fissionRate := 0:
fusionRate := 0:

mname := 'alf':
simOutput := {{'Fasta', 'Newick', 'MSA', NULL}}:
"""

# Darwin recurses deeply and crashes on the default stack, so we raise the
# limit first like ALF's launcher does ('ulimit -s hard' on macOS, 'unlimited'
# on Linux). This goes through a shell because resource.setrlimit cannot raise
# the stack limit on macOS.
LAUNCH = 'ulimit -s "$1" 2>/dev/null || ulimit -s hard; shift; exec "$@"'


def log(message):
    print(message, file=sys.stderr, flush=True)


# (header, bases) of the reference, or of its first `length` bases.
def load_reference(length):
    if not Path(REFERENCE).exists():
        raise SystemExit(f"{REFERENCE} not found; {DOWNLOAD}")
    records = read_fasta(REFERENCE)
    if not records:
        raise SystemExit(f"{REFERENCE}: no FASTA records")
    if len(records) > 1:
        log(f"warning: {REFERENCE} has {len(records)} records; using only the first ({records[0][0]})")
    header, raw = records[0]
    seq, dropped = clean(raw)
    if dropped:
        log(f"warning: dropped {dropped} non-ACGT characters from the reference")
    if length is not None:
        if not 0 < length <= len(seq):
            raise SystemExit(f"the reference has {len(seq)} bases, asked for {length}")
        seq, header = seq[:length], f"{header} [region 0..{length}]"
    return header, seq


# The Darwin interpreter for this machine. The macOS binary is called directly because ALF's
# bin/alfdarwin script refuses Apple silicon, where it runs through Rosetta.
def darwin_binary():
    system, machine = platform.system(), platform.machine()
    if system == "Linux" and machine == "x86_64":
        name = "alfdarwin.linux64"
    elif system == "Darwin" and machine in ("x86_64", "arm64"):
        name = "alfdarwin.mac64"
    else:
        raise SystemExit(f"ALF ships no Darwin binary for {system} {machine}")
    binary = ALF_HOME / "bin" / name
    if not binary.exists():
        raise SystemExit(f"{binary} not found; {DOWNLOAD}")
    return binary


# Cut a sequence into consecutive loci, as (start, bases) pairs. A final piece
# shorter than half a locus is added to the one before it.
def split_loci(sequence, locus_length):
    loci = [(i, sequence[i:i + locus_length]) for i in range(0, len(sequence), locus_length)]
    if len(loci) > 1 and len(loci[-1][1]) < locus_length / 2:
        start, last = loci[-2]
        loci[-2:] = [(start, last + loci[-1][1])]
    return loci


def locus_id(index, start, length):
    return f"L{index + 1:06d}_{start}_{start + length}"


# Write the root genome as a Darwin database of nucleotide entries, as ALF's bin/fasta2darwin -d does.
def write_root_db(path, loci):
    with open(path, "w") as fh:
        fh.write("<5LETTERNAME>ROOTG</5LETTERNAME>\n<OS>Unknown</OS>\n<KINGDOM>Unknown</KINGDOM>\n")
        for index, (start, bases) in enumerate(loci):
            fh.write(f"<E><ID>{locus_id(index, start, len(bases))}</ID><SEQ>AAA</SEQ><DNA>{bases}</DNA></E>\n")


# Frequencies of A, C, G, T. T takes what rounding the other three leaves, so they add up to 1.
def base_frequencies(sequence):
    total = len(sequence) or 1
    a, c, g = [round(sequence.count(base) / total, 6) for base in "ACG"]
    return [a, c, g, round(1 - a - c - g, 6)]


def parameter_file(root_db, frequencies, species, divergence, seed):
    shown = "[" + ", ".join(f"{value:.10g}" for value in frequencies) + "]"
    return PARAMETERS.format(seed=seed, root_db=root_db, frequencies=shown, species=species,
                             divergence=f"{divergence:.10g}")


# Evolve the first ref_length bases of the reference (None for all of it) into
# `species` genomes with ALF. Returns out/alf. Stops if out/alf already exists.
def make_genomes(ref_length, species, divergence, seed, out):
    binary = darwin_binary()  # fail before any work if ALF is missing
    out = Path(out)
    if (out / RUN_NAME).exists():
        raise SystemExit(f"{out / RUN_NAME} already exists; choose another folder or remove it first")
    header, ref = load_reference(ref_length)
    loci = split_loci(ref, LOCUS_LENGTH)
    out.mkdir(parents=True, exist_ok=True)
    out = out.resolve()
    if "'" in str(out):
        raise SystemExit(f"ALF cannot read a path that contains a quote: {out}")
    records = [(locus_id(i, start, len(bases)), bases) for i, (start, bases) in enumerate(loci)]
    write_fasta(out / "root_loci.fasta", records)
    write_root_db(out / "root.db", loci)
    params_file = out / "alf-params.drw"
    params_file.write_text(parameter_file(out / "root.db", base_frequencies(ref), species, divergence, seed))
    run = {
        "kind": "alf",
        "alf": {"version": ALF_VERSION, "url": ALF_URL},
        "reference": {"header": header, "length": len(ref), "sha256": hashlib.sha256(ref.encode()).hexdigest()},
        "loci": len(loci), "locus_length": LOCUS_LENGTH,
        "species": species, "divergence": divergence, "seed": seed,
        "note": "ALF's own output is in alf/, unmodified. One FASTA per species (alf/DB/SE###_dna.fa), "
                "one record per locus. The model is in alf-params.drw.",
    }
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")

    start = time.time()
    log(f"  running ALF: {len(loci)} loci, {len(ref)} bases, divergence {divergence:g} -> {out}")
    limit = "unlimited" if platform.system() == "Linux" else "hard"
    command = ["/bin/sh", "-c", LAUNCH, "sh", limit, str(binary), "-l", str(ALF_HOME / "lib")]
    program = f"paramfile := '{params_file}': wdir := '{out}': ReadProgram(libname.'/simulator/evolstart.drw'): done:\n"
    log_path = out / "alf.log"
    with open(log_path, "w") as log_file:
        result = subprocess.run(command, input=program, text=True, stdout=log_file, stderr=subprocess.STDOUT, cwd=out)
    if result.returncode != 0 or FINISHED not in log_path.read_text(errors="replace"):
        raise SystemExit(f"ALF did not finish (exit status {result.returncode}); see {log_path}")
    run_dir = out / RUN_NAME
    log(f"  {run_dir}: {len(list(run_dir.glob('DB/SE*_dna.fa')))} genomes in {time.time() - start:.0f} s")
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate 16 related genomes per divergence with ALF.")
    parser.add_argument("--small", action="store_true", help="first 100 kb of the reference, written to data/alf_small")
    parser.add_argument("--divergence", type=float, nargs="+", default=[0.001, 0.01],
                        help="one collection of 16 genomes per value (default 0.001 0.01)")
    args = parser.parse_args()
    folder = Path("data/alf_small" if args.small else "data/alf")
    for divergence in args.divergence:
        make_genomes(100_000 if args.small else None, 16, divergence, 0, folder / f"d{divergence:g}")
