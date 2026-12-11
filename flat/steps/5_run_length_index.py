"""Step 5: the final index, the BWT kept as runs, and ropebwt3 on the same genomes.

    python flat/steps/5_run_length_index.py          # 100 kb collections, a few seconds
    python flat/steps/5_run_length_index.py --full   # 4, 8 and 16 genomes of 4.6 Mb at 1% divergence
    python flat/steps/5_run_length_index.py --ropebwt3 /path/to/ropebwt3 [--full]

The BWT of similar genomes is mostly long runs of one character, so the plain
BWT of step 4 is replaced by one byte per run with a small table per 256 rows
for rank. This is the index in flat/bwt.py (see "The run-length store and
rank" there); this script only measures it. The document array is not
compressed, and the table shows how much of the index it now is.

For each collection the script builds the index (bwt.build_index), adds up
the bytes it keeps, times the assignment of the same 5,000 reads of 150 bases
as step 4 (once without errors, once with 1% errors), saves the index to a
file and loads it back, and checks that the loaded index assigns every read
to the same genomes. The collections (each genome indexed with its reverse
complement):

    unrelated   16 random genomes of 100 kb
    0.1%, 1%    16 ALF genomes of 100 kb at that divergence (data/alf_small)
    identical   16 copies of one of those genomes
    full ...    ALF genomes of 4.6 Mb (data/alf), only with --full

ropebwt3 (https://github.com/lh3/ropebwt3) is not part of this project. Clone
it, run make, and pass the path to the binary with --ropebwt3. Both tools
then index the same sequences in the same order, every genome and its reverse
complement, and the script also

    checks    that our BWT and ropebwt3's are the same string (bwt_identical)
    build     times ropebwt3's build and records its peak memory, once with 1
              thread and once with 4
    size      records the size of ropebwt3's .fmd file
    search    times ropebwt3 mem -l20 on the same two read sets, and checks
              that both tools count the same occurrences of every error-free
              read (counts_identical)

The two tools do not do quite the same job. Our build includes the document
array (which genome each row belongs to), and ropebwt3 builds the BWT only.
Our search is bwt.assign, which finds pieces of at least 20 bases and their
genomes. ropebwt3's is mem -l20, which finds maximal exact matches and their
counts without genomes, and its time includes loading the index. ropebwt3 is
timed as a whole process.

Every collection is measured in a process of its own (this script started
again with --collection NAME), so that the peak memory belongs to that build
alone. Our times are taken after numba has compiled. One core, one run.

Writes flat/results/steps/5_run_length_index.tsv, one row per collection. A
run replaces the rows of the collections it ran and keeps the others. The
ropebwt3 columns are only there when --ropebwt3 was given.

    symbols, runs          length of the BWT and its number of runs
    build_seconds          SA-IS plus the run-length encoding
    peak_rss_bytes         peak resident memory of the process right after the
                           build, which includes Python, numba and the genomes
    index_bytes            everything the index keeps
    bwt_bytes, doc_bytes   the part of it that is the run-length BWT with its
                           block table, and the part that is the document array
    search_seconds_...     assigning the 5,000 reads
    save_seconds, file_bytes, load_seconds   the index as one .npz file
    loaded_same            whether the loaded index gives the same assignments
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # flat/, where bwt.py and data.py are

import bwt
from data import cut_reads, load_collection, peak_memory, random_genomes, rng_for, run_program, saved_rows, write_table

TABLE = "flat/results/steps/5_run_length_index.tsv"
SEED = 447
SMALL = ["unrelated", "0.1%", "1%", "identical"]
FULL = ["full 1%, 4 genomes", "full 1%, 8 genomes", "full 1%, 16 genomes"]
FOLDERS = {"0.1%": ("data/alf_small/d0.001", 16), "1%": ("data/alf_small/d0.01", 16),
           "full 1%, 4 genomes": ("data/alf/d0.01", 4), "full 1%, 8 genomes": ("data/alf/d0.01", 8),
           "full 1%, 16 genomes": ("data/alf/d0.01", 16), "full 0.1%, 16 genomes": ("data/alf/d0.001", 16)}
TINY = ["ACGTACGTTGCA", "ACGTTCGTTGCA", "TTGACA"]  # numba compiles on these before anything is timed
NUM_READS = 5000
READ_LENGTH = 150
MIN_LENGTH = bwt.DEFAULT_MIN_LENGTH  # shortest matching piece of a read that votes
ERROR_RATES = [0.0, 0.01]
THREADS = 4  # for ropebwt3's multi-threaded build


# ============================================================ ropebwt3

def whole_read_counts(mem_output, num_reads):
    """Occurrences of each whole read, from ropebwt3 mem output (name, start, end, count)."""
    counts = [0] * num_reads
    for line in Path(mem_output).read_text().splitlines():
        name, start, end, count = line.split("\t")[:4]
        if int(start) == 0 and int(end) == READ_LENGTH:
            counts[int(name[3:]) - 1] = int(count)  # ropebwt3 names line i "seqi", from 1
    return counts


def measure_ropebwt3(ropebwt3, genomes, read_sets, index, work):
    """Run ropebwt3 on the same genomes and reads and compare it with our
    index. work is a temporary folder. Returns the extra columns of the row."""
    # ropebwt3 reads one sequence per line, so the genomes and reads are written that way
    genomes_file = str(work / "genomes.txt")
    Path(genomes_file).write_text("\n".join(genomes) + "\n")
    read_files = []
    for rate, reads in zip(ERROR_RATES, read_sets):
        read_files.append(str(work / f"reads_e{rate:g}.txt"))
        Path(read_files[-1]).write_text("\n".join(reads) + "\n")

    columns = {}
    fmd = str(work / "index.fmd")
    for threads in [1, THREADS]:
        seconds, rss = run_program([ropebwt3, "build", "-t", str(threads), "-d", "-o", fmd, "-L", genomes_file])
        columns[f"ropebwt3_build_seconds_{threads}_threads"] = round(seconds, 2)
        columns[f"ropebwt3_build_peak_rss_bytes_{threads}_threads"] = rss
    columns["ropebwt3_index_bytes"] = Path(fmd).stat().st_size

    plain = work / "bwt.txt"
    run_program([ropebwt3, "build", "-t", str(THREADS), "-o", str(plain), "-L", genomes_file])
    their_bwt = plain.read_bytes().replace(b"\n", b"")
    letters = np.frombuffer(bwt.SYMBOLS.encode(), dtype=np.uint8)
    our_bwt = letters[bwt.plain_bwt(index)].tobytes()
    columns["bwt_identical"] = hashlib.sha256(their_bwt).hexdigest() == hashlib.sha256(our_bwt).hexdigest()

    for rate, path in zip(ERROR_RATES, read_files):
        output = work / f"mem_e{rate:g}.tsv"
        with open(output, "w") as out:
            seconds, rss = run_program([ropebwt3, "mem", "-t", "1", "-l", str(MIN_LENGTH), "-L", fmd, path], stdout=out)
        columns[f"ropebwt3_search_seconds_{rate:.0%}_errors"] = round(seconds, 3)
        columns[f"ropebwt3_search_peak_rss_bytes_{rate:.0%}_errors"] = rss
    their_counts = whole_read_counts(work / "mem_e0.tsv", NUM_READS)
    columns["counts_identical"] = their_counts == [bwt.count(index, read) for read in read_sets[0]]
    return columns


# ============================================================ measuring

def genomes_of(name):
    """The genomes of a collection, by its name in the table."""
    if name == "unrelated":
        return random_genomes(100_000, 16, SEED)
    if name == "identical":
        return load_collection("data/alf_small/d0.01", 1) * 16
    folder, count = FOLDERS[name]
    return load_collection(folder, count)


def sample_reads(genomes, error_rate):
    """NUM_READS reads of READ_LENGTH bases from uniformly chosen positions of
    the genomes, either strand, with substitution errors. The same genomes
    and error rate give the same reads as in step 4."""
    rng = rng_for(SEED, "read_assignment", "ropebwt3_comparison", len(genomes), error_rate)
    return cut_reads(genomes, rng, NUM_READS, READ_LENGTH, error_rate)[0]


def measure(name, ropebwt3):
    """Build and use the index of one collection. Returns its row of the table."""
    tiny = bwt.build_index(TINY)
    bwt.assign(tiny, TINY, 4)
    bwt.count(tiny, "ACGT")
    genomes = genomes_of(name)
    start = time.perf_counter()
    index = bwt.build_index(genomes)
    seconds = time.perf_counter() - start
    row = {"collection": name, "genomes": len(genomes), "symbols": int(index.first[5]), "runs": 0,
           "build_seconds": round(seconds, 2), "peak_rss_bytes": peak_memory(),
           "index_bytes": bwt.index_bytes(index),
           "bwt_bytes": index.runs.nbytes + index.start.nbytes + index.occ.nbytes, "doc_bytes": index.doc.nbytes}

    read_sets = [sample_reads(genomes, rate) for rate in ERROR_RATES]
    assigned = []
    for rate, reads in zip(ERROR_RATES, read_sets):
        start = time.perf_counter()
        assigned.append(bwt.assign(index, reads, MIN_LENGTH))
        row[f"search_seconds_{rate:.0%}_errors"] = round(time.perf_counter() - start, 3)

    with tempfile.TemporaryDirectory() as work:
        start = time.perf_counter()
        saved = bwt.save_index(index, Path(work) / "index")
        row["save_seconds"] = round(time.perf_counter() - start, 3)
        row["file_bytes"] = saved.stat().st_size
        start = time.perf_counter()
        loaded = bwt.load_index(saved)
        row["load_seconds"] = round(time.perf_counter() - start, 3)
        row["loaded_same"] = all(got == bwt.assign(loaded, reads, MIN_LENGTH)
                                 for got, reads in zip(assigned, read_sets))
        # counted only now, after the memory reading, because the plain BWT has to be decoded for it
        row["runs"] = bwt.count_runs(bwt.plain_bwt(index))
        if ropebwt3:
            row.update(measure_ropebwt3(ropebwt3, genomes, read_sets, index, Path(work)))
    return row


def run(names):
    """Measure every collection in a process of its own and write the table."""
    rows = [row for row in saved_rows(TABLE) if row["collection"] not in names]  # keep the other collections
    for name in names:
        command = [sys.executable, __file__, *sys.argv[1:], "--collection", name]
        row = json.loads(subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True).stdout)
        rows.append(row)
        write_table(TABLE, rows)
        print(f"{name:22s} {row['genomes']:2d} genomes  build {row['build_seconds']:6.2f} s  "
              f"index {row['index_bytes'] / 1e6:7.2f} MB ({row['doc_bytes'] / row['index_bytes']:.0%} document array)  "
              f"{NUM_READS} reads {row['search_seconds_0%_errors']:.3f} s, "
              f"with errors {row['search_seconds_1%_errors']:.3f} s  loaded index same: {row['loaded_same']}",
              flush=True)
        if "bwt_identical" in row:
            print(f"{'':22s} ropebwt3: build {row['ropebwt3_build_seconds_1_threads']:.2f} s, file "
                  f"{row['ropebwt3_index_bytes'] / 1e6:.2f} MB, same BWT: {row['bwt_identical']}, "
                  f"same counts: {row['counts_identical']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Size and speed of the final index (run-length BWT), and ropebwt3.")
    parser.add_argument("--full", action="store_true", help="run the 4.6 Mb collections instead of the 100 kb ones")
    parser.add_argument("--ropebwt3", metavar="PATH", help="path to a ropebwt3 binary to compare with")
    parser.add_argument("--collection", help="measure this one collection and print its row (the script calls itself)")
    args = parser.parse_args()
    if args.collection:
        print(json.dumps(measure(args.collection, args.ropebwt3)))
    else:
        run(FULL if args.full else SMALL)
