"""ropebwt3 on the same genomes and reads as version 5 as an outside reference.

    python pangenome/versions/ropebwt3_comparison.py /path/to/ropebwt3          # 100 kb collections
    python pangenome/versions/ropebwt3_comparison.py /path/to/ropebwt3 --full   # 4, 8 and 16 genomes of 4.6 Mb

ropebwt3 (https://github.com/lh3/ropebwt3) is built separately. For each
collection the script times ropebwt3 build with 1 and 4 threads and
ropebwt3 mem -l20 on the reads of version 5, records the size of its .fmd
file, and checks that its BWT is the same string as ours (bwt_identical) and
that both count the same occurrences of every error-free read
(counts_identical). ropebwt3 builds no document array and is timed as a whole
process, so its search time includes loading its index.

"""

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # pangenome/, where bwt.py and data.py are

import bwt
from data import cut_reads, load_collection, random_genomes, rng_for, run_program, saved_rows, write_table

TABLE = "pangenome/results/versions/ropebwt3_comparison.tsv"
SEED = 447
SMALL = ["unrelated", "0.1%", "1%", "identical"]
FULL = ["full 1%, 4 genomes", "full 1%, 8 genomes", "full 1%, 16 genomes"]
FOLDERS = {"0.1%": ("data/alf_small/d0.001", 16), "1%": ("data/alf_small/d0.01", 16),
           "full 1%, 4 genomes": ("data/alf/d0.01", 4), "full 1%, 8 genomes": ("data/alf/d0.01", 8),
           "full 1%, 16 genomes": ("data/alf/d0.01", 16)}
NUM_READS = 5000
READ_LENGTH = 150
MIN_LENGTH = bwt.DEFAULT_MIN_LENGTH  # shortest match ropebwt3 mem reports, as in our read voting
ERROR_RATES = [0.0, 0.01]
THREADS = 4  # for ropebwt3's multi-threaded build


def genomes_of(name):
    if name == "unrelated":
        return random_genomes(100_000, 16, SEED)
    if name == "identical":
        return load_collection("data/alf_small/d0.01", 1) * 16
    folder, count = FOLDERS[name]
    return load_collection(folder, count)


# NUM_READS reads (sequences only), the same as in versions 4 and 5 for the same genomes and error rate.
def sample_reads(genomes, error_rate):
    rng = rng_for(SEED, "read_assignment", "ropebwt3_comparison", len(genomes), error_rate)
    return cut_reads(genomes, rng, NUM_READS, READ_LENGTH, error_rate)[0]


# Occurrences of each whole read, from ropebwt3 mem output (name, start, end, count).
def whole_read_counts(mem_output, num_reads):
    counts = [0] * num_reads
    for line in Path(mem_output).read_text().splitlines():
        name, start, end, count = line.split("\t")[:4]
        if int(start) == 0 and int(end) == READ_LENGTH:
            counts[int(name[3:]) - 1] = int(count)  # ropebwt3 names line i "seqi", from 1
    return counts


# Run ropebwt3 on one collection (work is a temporary folder). Returns its row of the table.
def measure(ropebwt3, name, work):
    genomes = genomes_of(name)
    read_sets = [sample_reads(genomes, rate) for rate in ERROR_RATES]
    index = bwt.build_index(genomes)  # ours, to compare the BWT and the counts with

    # ropebwt3 reads one sequence per line, so the genomes and reads are written that way
    genomes_file = str(work / "genomes.txt")
    Path(genomes_file).write_text("\n".join(genomes) + "\n")
    read_files = []
    for rate, reads in zip(ERROR_RATES, read_sets):
        read_files.append(str(work / f"reads_e{rate:g}.txt"))
        Path(read_files[-1]).write_text("\n".join(reads) + "\n")

    row = {"collection": name, "genomes": len(genomes), "symbols": int(index.first[5])}
    fmd = str(work / "index.fmd")
    for threads in [1, THREADS]:
        seconds, rss = run_program([ropebwt3, "build", "-t", str(threads), "-d", "-o", fmd, "-L", genomes_file])
        row[f"build_seconds_{threads}_threads"] = round(seconds, 2)
        row[f"build_peak_rss_bytes_{threads}_threads"] = rss
    row["index_bytes"] = Path(fmd).stat().st_size

    plain = work / "bwt.txt"
    run_program([ropebwt3, "build", "-t", str(THREADS), "-o", str(plain), "-L", genomes_file])
    their_bwt = plain.read_bytes().replace(b"\n", b"")
    letters = np.frombuffer(bwt.SYMBOLS.encode(), dtype=np.uint8)
    our_bwt = letters[bwt.plain_bwt(index)].tobytes()
    row["bwt_identical"] = hashlib.sha256(their_bwt).hexdigest() == hashlib.sha256(our_bwt).hexdigest()

    for rate, path in zip(ERROR_RATES, read_files):
        output = work / f"mem_e{rate:g}.tsv"
        with open(output, "w") as out:
            seconds, rss = run_program([ropebwt3, "mem", "-t", "1", "-l", str(MIN_LENGTH), "-L", fmd, path], stdout=out)
        row[f"search_seconds_{rate:.0%}_errors"] = round(seconds, 3)
        row[f"search_peak_rss_bytes_{rate:.0%}_errors"] = rss
    their_counts = whole_read_counts(work / "mem_e0.tsv", NUM_READS)
    row["counts_identical"] = their_counts == [bwt.count(index, read) for read in read_sets[0]]
    return row


def run(ropebwt3, names):
    rows = [row for row in saved_rows(TABLE) if row["collection"] not in names]  # keep the other collections
    for name in names:
        with tempfile.TemporaryDirectory() as work:
            row = measure(ropebwt3, name, Path(work))
        rows.append(row)
        write_table(TABLE, rows)
        print(f"{name:22s} build {row['build_seconds_1_threads']:.2f} s, file {row['index_bytes'] / 1e6:.2f} MB, "
              f"{NUM_READS} reads {row['search_seconds_0%_errors']:.3f} s, "
              f"same BWT: {row['bwt_identical']}, same counts: {row['counts_identical']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ropebwt3 on the genomes and reads of version 5.")
    parser.add_argument("ropebwt3", metavar="PATH", help="path to a ropebwt3 binary")
    parser.add_argument("--full", action="store_true", help="run the 4.6 Mb collections instead of the 100 kb ones")
    args = parser.parse_args()
    run(args.ropebwt3, FULL if args.full else SMALL)
