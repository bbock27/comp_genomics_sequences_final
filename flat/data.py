"""Everything that is not an index: sequences, genome collections, reads with
their true genome sets, scoring, and the small helpers every script needs.

Sections, in order:

    sequences     FASTA, reverse complement, seeded random generators,
                  DNA as small integers
    collections   the genomes of a collection folder (a genomes.fasta or an
                  ALF run) and the true distances of an ALF run
    reads         reads sampled from the genomes and the genomes each one
                  really belongs to
    scoring       votes to an assignment, and scores against the truth
    helpers       tables, time and memory

Genomes are plain Python strings over A, C, G, T. Genome i of a list is called
genome i everywhere; in an ALF run that is species SE00(i+1).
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


# ============================================================ sequences

def derive_seed(*parts):
    """A 64-bit seed from a base seed and any number of labels, so each random
    stream gets its own seed."""
    text = "/".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def rng_for(*parts):
    """A random.Random seeded by derive_seed(*parts). The same parts always
    give the same stream, for example rng_for(447, "reads", 0.01)."""
    return random.Random(derive_seed(*parts))


def random_sequence(rng, length):
    """A uniformly random ACGT string."""
    return "".join(rng.choices(ALPHABET, k=length))


def random_genomes(length, copies, seed):
    """Unrelated uniformly random genomes, a control that shares nothing."""
    return [random_sequence(rng_for(seed, "control", i), length) for i in range(copies)]


def revcomp(seq):
    """The reverse complement of a DNA string."""
    return reverse_complement(seq)


def clean(seq):
    """Uppercase and drop every character outside ACGT. Returns the cleaned
    sequence and the number of characters dropped."""
    upper = seq.upper()
    if set(upper) <= set(ALPHABET):
        return upper, 0
    kept = "".join(c for c in upper if c in ALPHABET)
    return kept, len(upper) - len(kept)


def read_fasta(path):
    """Read a FASTA file into a list of (header without '>', sequence)."""
    with open(path) as fh:
        first = fh.read(1)
        if first not in ("", ">"):
            raise ValueError(f"{path}: sequence data before first header")
        fh.seek(0)
        return list(SimpleFastaParser(fh))


def _title(record):
    return record.id


def write_fasta(path, records, width=80):
    """Write (header, sequence) records. width=0 puts each sequence on one line."""
    with open(path, "w") as fh:
        writer = FastaWriter(fh, wrap=width if width > 0 else None, record2title=_title)
        for header, seq in records:
            writer.write_record(SeqRecord(Seq(seq), id=header, description=""))


# DNA as small integers. This is the only place that maps bases to numbers.
#
# codes     A, C, G, T -> 0, 1, 2, 3 and anything else -> 4. Two bits per
#           base, used for packed k-mers.
# symbols   A, C, G, T -> 1, 2, 3, 4 and anything else -> 0. The alphabet of
#           the BWT, where 0 is a sequence terminator.

INVALID = 4  # the code of a character that is not a base

_CODES = np.full(256, INVALID, dtype=np.uint8)
_SYMBOLS = np.zeros(256, dtype=np.uint8)
for _i, _c in enumerate(ALPHABET):
    _CODES[ord(_c)] = _i
    _SYMBOLS[ord(_c)] = _i + 1


def _bytes(sequence):
    return np.frombuffer(sequence.encode("ascii", "replace"), dtype=np.uint8)


def codes(sequence):
    """One uint8 per character: 0..3 for A, C, G, T and 4 for anything else."""
    return _CODES[_bytes(sequence)]


def symbols(sequence):
    """One uint8 per character: 1..4 for A, C, G, T and 0 for anything else."""
    return _SYMBOLS[_bytes(sequence)]


def joined(reads, encode):
    """All reads encoded end to end in one array (encode is codes or symbols),
    plus offsets. Read i is at [offsets[i], offsets[i + 1])."""
    offsets = np.zeros(len(reads) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(r) for r in reads])
    return encode("".join(reads)), offsets


def packed_kmers(sequence, k):
    """The k-mer starting at every position of an ACGT string, two bits per
    base in one uint64 each (k at most 32)."""
    n = len(sequence) - k + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    bases = codes(sequence).astype(np.uint64)
    out = np.zeros(n, dtype=np.uint64)
    for j in range(k):
        out = (out << np.uint64(2)) | bases[j : j + n]
    return out


# ============================================================ collections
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


def genome_name(i):
    """The name of genome i in tables: g000, g001, ..."""
    return f"g{i:03d}"


def find_run(directory):
    """The ALF run in a folder: the folder itself or its alf/ subfolder,
    whichever holds DB/SE###_dna.fa. None if neither does."""
    directory = Path(directory)
    for candidate in (directory, directory / "alf"):
        db = candidate / "DB"
        if db.is_dir() and any(_SPECIES_FILE.match(p.name) for p in db.iterdir()):
            return candidate
    return None


def species_files(run):
    """DB/SE###_dna.fa of an ALF run (as find_run returns it), in species order."""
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


def load_collection(directory, num_genomes=None):
    """The first num_genomes genomes (default: all) of a collection folder,
    as a list of strings. The folder holds a genomes.fasta or is an ALF run."""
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


def true_distances(directory, num_genomes=None):
    """True distance between every two of the first num_genomes genomes
    (default: all) of an ALF run, as a square numpy array. None when the
    folder is not an ALF run, because only ALF gives a ground truth.

    The distance of a pair is counted on ALF's true alignments: the columns
    where the two genomes differ (a mismatch, or a base against a gap) divided
    by the columns where at least one of them has a base.
    """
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


# ============================================================ reads
#
# A read is a window of a genome, taken from either strand, with substitution
# errors. Its true set is every genome that contains the error-free window on
# either strand, since each of those is an equally correct answer to "which
# genome is this read from".

def pick_window(genomes, rng, length):
    """Pick (genome, offset) uniformly over all windows of the given length."""
    weights = [max(len(g) - length + 1, 0) for g in genomes]
    if not any(weights):
        raise ValueError(f"no genome is at least {length} bases long")
    g = rng.choices(range(len(genomes)), weights=weights)[0] if len(genomes) > 1 else 0
    return g, rng.randrange(weights[g])


def substitute(seq, rng, rate):
    """Replace each base by a different one, independently with probability rate."""
    if rate <= 0:
        return seq
    chars = list(seq)
    for i, c in enumerate(chars):
        if rng.random() < rate:
            chars[i] = rng.choice([b for b in ALPHABET if b != c])
    return "".join(chars)


def cut_reads(genomes, rng, num, length, error_rate):
    """Cut num reads of the given length from uniformly chosen positions.
    Returns (reads, source genome of each, error-free forward-strand window
    of each). About half the reads are the reverse complement of their window."""
    reads, sources, windows = [], [], []
    for _ in range(num):
        g, offset = pick_window(genomes, rng, length)
        window = genomes[g][offset:offset + length]
        seq = revcomp(window) if rng.random() < 0.5 else window
        reads.append(substitute(seq, rng, error_rate))
        sources.append(g)
        windows.append(window)
    return reads, sources, windows


def exact_presence(patterns, genomes):
    """For each pattern, the sorted list of genomes that contain it (forward
    strand only). A brute-force check that uses neither index. Patterns must
    be ACGT strings, and there must be at least one.

    Each genome is scanned once for all patterns together. The first bases of
    every pattern (up to 32, or the length of the shortest pattern) are packed
    into a 2-bit k-mer, the anchor. Every position of the genome whose k-mer
    is some pattern's anchor is then checked with a full string comparison.
    """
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


def true_sets(windows, genomes):
    """For each window, the genomes that contain it on either strand. The
    genomes are scanned twice, once for the windows and once for their
    reverse complements."""
    forward = exact_presence(windows, genomes)
    reverse = exact_presence([revcomp(w) for w in windows], genomes)
    return [sorted(set(f) | set(r)) for f, r in zip(forward, reverse)]


@dataclass
class ReadSet:
    """Reads with what is known about each.

    ids        one name per read (r000000, r000001, ...)
    sequences  the reads
    truth      {read id: (source genome, true set)}
    """

    ids: list[str]
    sequences: list[str]
    truth: dict[str, tuple[int, list[int]]]


def sample_read_set(genomes, rng, num, length, error_rate):
    """Sample num reads from the genomes (see cut_reads) and work out the true
    set of each. Returns a ReadSet. The same rng state gives the same reads."""
    reads, sources, windows = cut_reads(genomes, rng, num, length, error_rate)
    ids = [f"r{i:06d}" for i in range(len(reads))]
    return ReadSet(ids, reads, dict(zip(ids, zip(sources, true_sets(windows, genomes)))))


# ============================================================ scoring
#
# What both indexes share after counting. Everything here takes arrays and
# lists and returns numbers.

def top_voted(votes):
    """For each row of votes (one read), the genomes that tie for the most
    votes, in increasing order. A read with no votes gets []."""
    best = votes.max(axis=1, initial=0)
    return [np.nonzero(row == top)[0].tolist() if top > 0 else [] for row, top in zip(votes, best)]


def spearman(x, y):
    """Spearman rank correlation (ties share their average rank)."""
    return float(spearmanr(x, y).statistic)


def agreement(distance, reference):
    """How well a distance matrix (lower = closer) agrees with a reference one.
    Returns the Spearman rank correlation over all pairs, and the number of
    genomes whose nearest neighbour by the distance is also a nearest
    neighbour by the reference (ties in the reference all count)."""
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


def score_reads(ids, assigned, truth):
    """Compare assigned genome sets with the true ones. assigned[i] is the
    sorted list of genomes read ids[i] was assigned to; truth is
    {read id: (source genome, true set)} as in a ReadSet. Reads not in truth
    are skipped. Returns a dictionary:

    reads         reads scored
    assigned      reads assigned to at least one genome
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


# ============================================================ helpers

def write_table(path, rows):
    """Write a list of dictionaries as a tab-separated table. The folder is
    made if it does not exist."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def read_table(path):
    """Read a tab-separated table as a pandas DataFrame."""
    return pd.read_csv(path, sep="\t")


def saved_rows(path):
    """The rows of a saved table as dictionaries of strings, exactly as
    written. [] if there is no table. Used to keep the rows of an earlier run
    when only part of a table is recomputed."""
    if not Path(path).exists():
        return []
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False).to_dict("records")


def time_and_memory(function, *args):
    """Run function(*args) twice: once for the time, then once under
    tracemalloc for the peak memory it allocates. tracemalloc slows the run
    down, so the second run is not timed. Returns (seconds, peak bytes)."""
    start = time.perf_counter()
    function(*args)
    seconds = time.perf_counter() - start
    tracemalloc.start()
    function(*args)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return seconds, peak


def _to_bytes(maxrss):
    """ru_maxrss in bytes. macOS reports bytes, Linux kilobytes."""
    return maxrss if sys.platform == "darwin" else maxrss * 1024


def peak_memory():
    """Peak resident memory of this process so far, in bytes."""
    return _to_bytes(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run_program(command, stdout=None):
    """Run an outside program (a list of arguments) and wait for it.
    Returns (seconds, peak resident memory of the program in bytes)."""
    start = time.perf_counter()
    process = subprocess.Popen(command, stdout=stdout, stderr=subprocess.DEVNULL)
    _pid, status, usage = os.wait4(process.pid, 0)
    seconds = time.perf_counter() - start
    if status != 0:
        raise SystemExit(f"failed: {' '.join(command)}")
    return seconds, _to_bytes(usage.ru_maxrss)
