"""Version 5: run length encoded BWT.

    python pangenome/versions/5_run_length_index.py          # 100 kb collections, a few seconds
    python pangenome/versions/5_run_length_index.py --full   # 4, 8 and 16 genomes of 4.6 Mb at 1% divergence

"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # pangenome/, where bwt.py and data.py are

import bwt
from data import cut_reads, load_collection, peak_memory, random_genomes, rng_for, saved_rows, write_table

TABLE = "pangenome/results/versions/5_run_length_index.tsv"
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


def genomes_of(name):
    if name == "unrelated":
        return random_genomes(100_000, 16, SEED)
    if name == "identical":
        return load_collection("data/alf_small/d0.01", 1) * 16
    folder, count = FOLDERS[name]
    return load_collection(folder, count)


# NUM_READS reads (sequences only), the same in versions 4 and 5 for the same genomes and error rate.
def sample_reads(genomes, error_rate):
    rng = rng_for(SEED, "read_assignment", "ropebwt3_comparison", len(genomes), error_rate)
    return cut_reads(genomes, rng, NUM_READS, READ_LENGTH, error_rate)[0]


# Build and use the index of one collection. Returns its row of the table.
def measure(name):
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
    return row


# Measure every collection in a process of its own and write the table.
def run(names):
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Size and speed of the final index (run-length BWT).")
    parser.add_argument("--full", action="store_true", help="run the 4.6 Mb collections instead of the 100 kb ones")
    parser.add_argument("--collection", help="measure this one collection and print its row (the script calls itself)")
    args = parser.parse_args()
    if args.collection:
        print(json.dumps(measure(args.collection)))
    else:
        run(FULL if args.full else SMALL)
