"""Everything that is not an index: sequences, genome collections, reads with
their true genome sets, scoring, and small helpers (tables, time, memory).

Genomes are plain strings over A, C, G, T. Genome i is entry i of the list of
genomes; in an ALF run it is species i + 1 (SE001 is genome 0).
"""

import hashlib
import os
import random
import re
import resource
import subprocess
import sys
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import AlignIO
from Bio.Seq import Seq, reverse_complement
from Bio.SeqIO.FastaIO import FastaWriter, SimpleFastaParser
from Bio.SeqRecord import SeqRecord
from scipy.stats import spearmanr

ALPHABET = "ACGT"


# A 64-bit seed from a base seed and any number of labels.
def derive_seed(*parts):
    text = "/".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


# A random.Random seeded by derive_seed(*parts), for example rng_for(447, "reads", 0.01).
def rng_for(*parts):
    return random.Random(derive_seed(*parts))


def random_sequence(rng, length):
    return "".join(rng.choices(ALPHABET, k=length))


# Unrelated random genomes, used as a control.
def random_genomes(length, copies, seed):
    return [random_sequence(rng_for(seed, "control", i), length) for i in range(copies)]


def revcomp(seq):
    return reverse_complement(seq)


# Uppercase and drop every non-ACGT character. Returns (sequence, number dropped).
def clean(seq):
    upper = seq.upper()
    if set(upper) <= set(ALPHABET):
        return upper, 0
    kept = "".join(c for c in upper if c in ALPHABET)
    return kept, len(upper) - len(kept)


# A list of (header without '>', sequence).
def read_fasta(path):
    with open(path) as fh:
        first = fh.read(1)
        if first not in ("", ">"):
            raise ValueError(f"{path}: sequence data before first header")
        fh.seek(0)
        return list(SimpleFastaParser(fh))


def _title(record):
    return record.id


# Write (header, sequence) records. width=0 puts each sequence on one line.
def write_fasta(path, records, width=80):
    with open(path, "w") as fh:
        writer = FastaWriter(fh, wrap=width if width > 0 else None, record2title=_title)
        for header, seq in records:
            writer.write_record(SeqRecord(Seq(seq), id=header, description=""))


# codes     A, C, G, T -> 0, 1, 2, 3 and anything else -> 4.
# symbols   A, C, G, T -> 1, 2, 3, 4 and anything else -> 0. 

INVALID = 4  # the code of a character that is not a base

# One uint8 per character: 0..3 for A, C, G, T and 4 for anything else.
def codes(sequence):
    text = np.frombuffer(sequence.encode("ascii", "replace"), dtype=np.uint8)
    out = np.full(len(text), INVALID, dtype=np.uint8)
    for code, letter in enumerate(ALPHABET):
        out[text == ord(letter)] = code
    return out


# One uint8 per character: 1..4 for A, C, G, T and 0 for anything else.
def symbols(sequence):
    return (codes(sequence) + 1) % 5


# All reads encoded end to end in one array (encode is codes or symbols).
# Returns (array, offsets); read i is at [offsets[i], offsets[i + 1]).
def joined(reads, encode):
    offsets = np.zeros(len(reads) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(r) for r in reads])
    return encode("".join(reads)), offsets


# The k-mer at every position of an ACGT string, as uint64 with two bits per base (k at most 32).
def packed_kmers(sequence, k):
    n = len(sequence) - k + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    bases = codes(sequence).astype(np.uint64)
    out = np.zeros(n, dtype=np.uint64)
    for j in range(k):
        out = (out << np.uint64(2)) | bases[j : j + n]
    return out


#
# On disk a collection is a folder in one of two layouts:
#
#     genomes.fasta   one FASTA file, one record per genome
#     an ALF run      read exactly as ALF wrote it. Nothing here writes or
#                     converts its files. The run is the folder ALF created
#                     (data/alf_small/d0.01/alf); the folder around it
#                     (data/alf_small/d0.01) is accepted too.
#
# In an ALF run, DB/SE001_dna.fa has one record per locus. A genome is those
# records joined in file order, which is the order of the loci on the
# chromosome. The true distances are counted on ALF's true alignments
# (MSA/MSA_<locus>_dna.fa).

_SPECIES_FILE = re.compile(r"^SE(\d+)_dna\.fa$")
_MSA_ROW = re.compile(r"^S(\d+)/")


# The name of genome i in tables: g000, g001, ...
def genome_name(i):
    return f"g{i:03d}"


# The ALF run in a folder: the folder or its alf/ subfolder, whichever holds DB/SE###_dna.fa; else None.
def find_run(directory):
    directory = Path(directory)
    for candidate in (directory, directory / "alf"):
        db = candidate / "DB"
        if db.is_dir() and any(_SPECIES_FILE.match(p.name) for p in db.iterdir()):
            return candidate
    return None


# DB/SE###_dna.fa of an ALF run (as find_run returns it), in species order.
def species_files(run):
    run = Path(run)
    numbered = []
    for path in (run / "DB").iterdir():
        match = _SPECIES_FILE.match(path.name)
        if match:
            numbered.append((int(match.group(1)), path))
    numbered.sort()
    if [number for number, _ in numbered] != list(range(1, len(numbered) + 1)):
        raise ValueError(f"{run / 'DB'}: species files are not numbered SE001 ... SE{len(numbered):03d}")
    return [path for _, path in numbered]


# The first num_genomes genomes (default: all) of a collection folder,
# as a list of strings. The folder holds a genomes.fasta or is an ALF run.
def load_collection(directory, num_genomes=None):
    directory = Path(directory)
    if (directory / "genomes.fasta").exists():
        records = read_fasta(directory / "genomes.fasta")
        if num_genomes is not None and num_genomes > len(records):
            raise ValueError(f"{directory} has only {len(records)} genomes, asked for {num_genomes}")
        return [seq for _, seq in records[:num_genomes]]
    run = find_run(directory)
    if run is None:
        raise FileNotFoundError(f"{directory} is not a collection: no genomes.fasta and not an ALF run")
    files = species_files(run)
    if num_genomes is not None:
        if num_genomes > len(files):
            raise ValueError(f"{run} has only {len(files)} genomes, asked for {num_genomes}")
        files = files[:num_genomes]
    return ["".join(seq for _, seq in read_fasta(path)) for path in files]


# Square array of the true distance of every pair among the first num_genomes genomes (default:
# all) of an ALF run; None if the folder is not an ALF run. Counted on ALF's true alignments: columns
# where the two differ (mismatch, or base against gap) divided by columns where at least one has a base.
def true_distances(directory, num_genomes=None):
    run = find_run(directory)
    if run is None:
        return None
    d = len(species_files(run)) if num_genomes is None else num_genomes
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


#
# A read is a window of a genome, taken from either strand, with substitution
# errors. Its true set is every genome that contains the error-free window on
# either strand, since each of those is an equally correct answer to "which
# genome is this read from".

# Pick (genome, offset) uniformly over all windows of the given length.
def pick_window(genomes, rng, length):
    weights = [max(len(g) - length + 1, 0) for g in genomes]
    if not any(weights):
        raise ValueError(f"no genome is at least {length} bases long")
    g = rng.choices(range(len(genomes)), weights=weights)[0] if len(genomes) > 1 else 0
    return g, rng.randrange(weights[g])


# Replace each base by a different one, independently with probability rate.
def substitute(seq, rng, rate):
    if rate <= 0:
        return seq
    chars = list(seq)
    for i, c in enumerate(chars):
        if rng.random() < rate:
            chars[i] = rng.choice([b for b in ALPHABET if b != c])
    return "".join(chars)


# Cut num reads from uniformly chosen positions; about half are reverse complemented.
# Returns (reads, source genome of each, error-free forward-strand window of each).
def cut_reads(genomes, rng, num, length, error_rate):
    reads, sources, windows = [], [], []
    for _ in range(num):
        g, offset = pick_window(genomes, rng, length)
        window = genomes[g][offset:offset + length]
        seq = revcomp(window) if rng.random() < 0.5 else window
        reads.append(substitute(seq, rng, error_rate))
        sources.append(g)
        windows.append(window)
    return reads, sources, windows


# For each pattern, the sorted list of genomes that contain it on the forward
# strand, by brute force. Needs at least one pattern, all of them ACGT strings.
def exact_presence(patterns, genomes):
    anchor = min(32, min(len(p) for p in patterns))

    by_anchor = {}
    for pi, p in enumerate(patterns):
        by_anchor.setdefault(int(packed_kmers(p[:anchor], anchor)[0]), []).append(pi)
    keys = np.fromiter(by_anchor.keys(), dtype=np.uint64, count=len(by_anchor))

    found = [set() for _ in patterns]
    for gi, g in enumerate(genomes):
        kmers = packed_kmers(g, anchor)
        hits = np.nonzero(np.isin(kmers, keys))[0]
        for pos, key in zip(hits.tolist(), kmers[hits].tolist()):
            for pi in by_anchor[key]:
                if gi not in found[pi] and g.startswith(patterns[pi], pos):
                    found[pi].add(gi)
    return [sorted(s) for s in found]


# For each window, the genomes that contain it on either strand.
def true_sets(windows, genomes):
    forward = exact_presence(windows, genomes)
    reverse = exact_presence([revcomp(w) for w in windows], genomes)
    return [sorted(set(f) | set(r)) for f, r in zip(forward, reverse)]


@dataclass
class ReadSet:
    """Reads named r000000, r000001, ... with truth = {read id: (source genome, true set)}."""

    ids: list[str]
    sequences: list[str]
    truth: dict[str, tuple[int, list[int]]]


# Sample num reads (see cut_reads) and work out the true set of each. Returns a ReadSet.
def sample_read_set(genomes, rng, num, length, error_rate):
    reads, sources, windows = cut_reads(genomes, rng, num, length, error_rate)
    ids = [f"r{i:06d}" for i in range(len(reads))]
    return ReadSet(ids, reads, dict(zip(ids, zip(sources, true_sets(windows, genomes)))))


#
# What both indexes share after counting. Everything here takes arrays and
# lists and returns numbers.

# For each row of votes (one read), the sorted genomes that tie for the most votes; [] if it has no votes.
def top_voted(votes):
    best = votes.max(axis=1, initial=0)
    return [np.nonzero(row == top)[0].tolist() if top > 0 else [] for row, top in zip(votes, best)]


def spearman(x, y):
    return float(spearmanr(x, y).statistic)


# How well a distance matrix agrees with a reference one. Returns (Spearman correlation over all
# pairs, number of genomes whose nearest neighbour by the distance is also a nearest neighbour by the
# reference). The correlation is 0.0 if every pair has the same distance.
def agreement(distance, reference):
    d = len(distance)
    iu = np.triu_indices(d, 1)
    m = distance.astype(float)
    t = reference.astype(float)
    np.fill_diagonal(m, np.inf)
    np.fill_diagonal(t, np.inf)
    best = m.argmin(axis=1)
    nearest = int(sum(t[a, best[a]] <= t[a].min() * (1 + 1e-9) for a in range(d)))
    # if every pair has the same distance there is nothing to rank
    correlation = 0.0 if np.ptp(distance[iu]) == 0 else spearman(distance[iu], reference[iu])
    return correlation, nearest


# Compare assigned genome sets with the true ones. assigned[i] is the sorted
# list of genomes of read ids[i]; truth is as in a ReadSet. Reads not in truth
# are skipped. Returns a dictionary:
#
# reads         reads scored
# assigned      reads assigned to at least one genome
# exact_set     reads whose assigned set equals the true set
# source_found  reads whose source genome is in the assigned set
# precision     assigned genomes that are true, averaged over assigned reads
# recall        true genomes that were assigned, averaged over reads
def score_reads(ids, assigned, truth):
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


# Write a list of dictionaries as a tab-separated table, making the folder if needed.
def write_table(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def read_table(path):
    return pd.read_csv(path, sep="\t")


# The rows of a saved table as dictionaries of strings; [] if there is no table.
def saved_rows(path):
    if not Path(path).exists():
        return []
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False).to_dict("records")


# Run function(*args) twice, once timed and once under tracemalloc. Returns (seconds, peak bytes allocated).
def time_and_memory(function, *args):
    start = time.perf_counter()
    function(*args)
    seconds = time.perf_counter() - start
    tracemalloc.start()
    function(*args)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return seconds, peak


# ru_maxrss in bytes. macOS reports bytes, Linux kilobytes.
def _to_bytes(maxrss):
    return maxrss if sys.platform == "darwin" else maxrss * 1024


# Peak resident memory of this process so far, in bytes.
def peak_memory():
    return _to_bytes(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


# Run an outside program (a list of arguments). Returns (seconds, its peak resident memory in bytes).
def run_program(command, stdout=None):
    start = time.perf_counter()
    process = subprocess.Popen(command, stdout=stdout, stderr=subprocess.DEVNULL)
    _pid, status, usage = os.wait4(process.pid, 0)
    seconds = time.perf_counter() - start
    if status != 0:
        raise SystemExit(f"failed: {' '.join(command)}")
    return seconds, _to_bytes(usage.ru_maxrss)
