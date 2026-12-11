"""Both steps of our BWT index against ropebwt3 (https://github.com/lh3/ropebwt3) on the same genomes.

    python -m experiments.index_steps /path/to/ropebwt3          # 16 genomes of 100 kb
    python -m experiments.index_steps /path/to/ropebwt3 --full   # 4, 8 and 16 genomes of 4.6 Mb

The genomes are ALF genomes at 1% divergence (data/alf_small/d0.01 and
data/alf/d0.01). Our index has two versions (pangenome.bwt.fm_index): baseline, and
run_length, which stores the BWT as runs. Both are measured the same way.
ropebwt3 is not part of this project. Clone it, run make, and pass the path
to the binary.

Both tools index the same sequences in the same order, every genome and its
reverse complement. For each collection the script

    checks    that our BWT and ropebwt3's are the same string (bwt_identical)
    build     times index construction and records peak memory. ropebwt3 is
              built once with 1 thread and once with 4.
    size      records what each tool keeps (index_bytes). For us that is the
              arrays in memory on the build and search rows and the saved file
              on the save, load and "loaded index" rows. For ropebwt3 it is
              the .fmd file.
    search    times exact matching of the same 5,000 reads of 150 bases, once
              without errors and once with 1% errors, and checks that both
              tools count the same occurrences of every error-free read
              (counts_identical)

The two tools do not do quite the same job. Our build includes the document
array (which genome each row belongs to), and ropebwt3 builds the BWT only.
Our search is assign(), which finds pieces of at least 20 bases and their
genomes. ropebwt3's is mem -l20, which finds maximal exact matches and their
counts without genomes, and its time includes loading the index. The closest
comparison is the "loaded index" rows. For those, each step's index is saved
and a new process loads the file and searches. Our load time is its own row.

Each of our measurements runs in its own process, and the times are taken
inside it after numba has compiled. peak_rss_bytes is the peak of the whole
process up to that point, so our search rows include the build and the
"loaded index" rows do not. ropebwt3 is timed as a whole process. One run each.

Writes results/index_steps/steps.tsv. A run replaces the rows of the
collections it ran and keeps the others.
"""

import argparse
import hashlib
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from pangenome.data.collection import read_genomes
from pangenome.bwt import BwtIndex
from pangenome.bwt.fm_index import VERSIONS as STEPS
from pangenome.bwt.text import SYMBOLS, count_runs

from .helpers import MIN_LENGTH, READ_LENGTH, peak_memory, run_program, sample_reads, saved_rows, write_table

TABLE = "results/index_steps/steps.tsv"
NUM_READS = 5000
ERROR_RATES = [0.0, 0.01]
THREADS = 4  # for ropebwt3's multi-threaded build
SMALL = [("data/alf_small/d0.01", 16)]
FULL = [("data/alf/d0.01", 4), ("data/alf/d0.01", 8), ("data/alf/d0.01", 16)]


def read_lines(path):
    return Path(path).read_text().split()


# ---------------------------------------------------------------- our index, in a process of its own

def compile_step(name):
    """Use the step on a tiny input so numba compiles before anything is timed."""
    tiny = STEPS[name].build(["ACGTACGTTGCA", "ACGTTCGTTGCA"])
    tiny.assign(["ACGTACGTTGCA"], 4)
    tiny.count("ACGT")


def time_searches(index, read_files):
    seconds = []
    for path in read_files:
        reads = read_lines(path)
        start = time.perf_counter()
        index.assign(reads, MIN_LENGTH)
        seconds.append(time.perf_counter() - start)
    return seconds


def ours(name, genomes_file, result_file, index_file, read_files):
    """Build one step's index, search with it, and save it. Runs in its own process
    (--ours) and writes the measurements to result_file as JSON."""
    compile_step(name)
    genomes = read_lines(genomes_file)
    start = time.perf_counter()
    index = STEPS[name].build(genomes)
    result = {"build_seconds": time.perf_counter() - start, "build_rss": peak_memory(),
              "symbols": int(index.first[-1])}
    result["index_bytes"] = index.nbytes
    result["search_seconds"] = time_searches(index, read_files)
    result["counts"] = [index.count(read) for read in read_lines(read_files[0])]
    result["total_rss"] = peak_memory()
    start = time.perf_counter()
    saved = index.save(index_file)
    result["save_seconds"] = time.perf_counter() - start
    result["saved_file"] = str(saved)
    result["file_bytes"] = saved.stat().st_size
    # done last, after the memory readings, because run_length has to decode its BWT here
    bwt = index.bwt
    letters = np.frombuffer(SYMBOLS.encode(), dtype=np.uint8)
    result["runs"] = count_runs(bwt)
    result["sha256"] = hashlib.sha256(letters[bwt].tobytes()).hexdigest()
    Path(result_file).write_text(json.dumps(result))


def ours_loaded(name, index_file, result_file, read_files):
    """Load a saved index and search with it, which is what a later session costs.
    Runs in its own process (--ours-loaded)."""
    compile_step(name)
    start = time.perf_counter()
    index = BwtIndex.load(index_file)
    result = {"load_seconds": time.perf_counter() - start}
    result["search_seconds"] = time_searches(index, read_files)
    result["counts"] = [index.count(read) for read in read_lines(read_files[0])]
    result["total_rss"] = peak_memory()
    Path(result_file).write_text(json.dumps(result))


# ---------------------------------------------------------------- the comparison

def whole_read_counts(mem_output, num_reads):
    """Occurrences of each whole read, from ropebwt3 mem output (name, start, end, count)."""
    counts = [0] * num_reads
    for line in Path(mem_output).read_text().splitlines():
        name, start, end, count = line.split("\t")[:4]
        if int(start) == 0 and int(end) == READ_LENGTH:
            counts[int(name[3:]) - 1] = int(count)  # ropebwt3 names line i "seqi", from 1
    return counts


def compare(ropebwt3, directory, num_genomes, work):
    """All rows for one collection. work is a temporary directory."""
    # ropebwt3 reads one sequence per line, so the genomes and reads are written that way
    genomes = read_genomes(directory, num_genomes)
    genomes_file = str(work / "genomes.txt")
    Path(genomes_file).write_text("\n".join(genomes) + "\n")
    read_files = []
    for rate in ERROR_RATES:
        reads = sample_reads(genomes, rate, "ropebwt3_comparison", NUM_READS).sequences
        read_files.append(str(work / f"reads_e{rate:g}.txt"))
        Path(read_files[-1]).write_text("\n".join(reads) + "\n")
    del genomes
    searches = [f"search {NUM_READS} reads, {rate:.0%} errors" for rate in ERROR_RATES]

    # ropebwt3 goes first because both steps are compared with it
    fmd = str(work / "index.fmd")
    their_builds = []
    for threads in [1, THREADS]:
        seconds, rss = run_program([ropebwt3, "build", "-t", str(threads), "-d", "-o", fmd, "-L", genomes_file])
        their_builds.append((threads, seconds, rss))
    plain = work / "bwt.txt"
    run_program([ropebwt3, "build", "-t", str(THREADS), "-o", str(plain), "-L", genomes_file])
    their_bwt = plain.read_bytes().replace(b"\n", b"")
    their_length = len(their_bwt)
    their_sha = hashlib.sha256(their_bwt).hexdigest()
    del their_bwt
    plain.unlink()
    their_searches = []
    for i, path in enumerate(read_files):
        output = work / f"mem_{i}.tsv"
        with open(output, "w") as out:
            their_searches.append(run_program([ropebwt3, "mem", "-t", "1", "-l", str(MIN_LENGTH), "-L", fmd, path],
                                              stdout=out))
    their_counts = whole_read_counts(work / "mem_0.tsv", NUM_READS)

    rows = []
    module = [sys.executable, "-m", "experiments.index_steps"]
    for name in STEPS:
        result_file = str(work / "ours.json")
        run_program(module + ["--ours", name, genomes_file, result_file, str(work / "ours_index")] + read_files)
        mine = json.loads(Path(result_file).read_text())
        same_bwt = their_length == mine["symbols"] and their_sha == mine["sha256"]
        row = {"collection": directory, "genomes": num_genomes, "bases_indexed": mine["symbols"],
               "runs": mine["runs"], "bwt_identical": same_bwt, "counts_identical": their_counts == mine["counts"],
               "tool": f"ours:{name}", "threads": 1, "host": platform.node()}
        rows.append({**row, "step": "build", "seconds": round(mine["build_seconds"], 2),
                     "peak_rss_bytes": mine["build_rss"], "index_bytes": mine["index_bytes"]})
        for i, search in enumerate(searches):
            rows.append({**row, "step": search, "seconds": round(mine["search_seconds"][i], 3),
                         "peak_rss_bytes": mine["total_rss"], "index_bytes": mine["index_bytes"]})
        print(f"{directory} {num_genomes} genomes  {name}: index {mine['index_bytes'] / 1e6:.1f} MB, same BWT as "
              f"ropebwt3: {same_bwt}, same counts: {their_counts == mine['counts']}", flush=True)
        run_program(module + ["--ours-loaded", name, mine["saved_file"], result_file] + read_files)
        loaded = json.loads(Path(result_file).read_text())
        row = {**row, "counts_identical": their_counts == loaded["counts"], "index_bytes": mine["file_bytes"]}
        rows.append({**row, "step": "save", "seconds": round(mine["save_seconds"], 2),
                     "peak_rss_bytes": mine["total_rss"]})
        rows.append({**row, "step": "load", "seconds": round(loaded["load_seconds"], 2),
                     "peak_rss_bytes": loaded["total_rss"]})
        for i, search in enumerate(searches):
            rows.append({**row, "step": f"{search}, loaded index",
                         "seconds": round(loaded["search_seconds"][i], 3), "peak_rss_bytes": loaded["total_rss"]})
        Path(mine["saved_file"]).unlink()

    row = {"collection": directory, "genomes": num_genomes, "bases_indexed": rows[0]["bases_indexed"],
           "runs": rows[0]["runs"], "bwt_identical": "", "counts_identical": "", "tool": "ropebwt3",
           "host": platform.node(), "index_bytes": Path(fmd).stat().st_size}
    for threads, seconds, rss in their_builds:
        rows.append({**row, "step": "build", "threads": threads, "seconds": round(seconds, 2),
                     "peak_rss_bytes": rss})
    for i, search in enumerate(searches):
        seconds, rss = their_searches[i]
        rows.append({**row, "step": f"{search}, loaded index", "threads": 1, "seconds": round(seconds, 3),
                     "peak_rss_bytes": rss})
    return rows


COLUMNS = ["collection", "genomes", "bases_indexed", "runs", "bwt_identical", "counts_identical", "tool", "step",
           "threads", "seconds", "peak_rss_bytes", "index_bytes", "host"]


def run(ropebwt3, full):
    collections = FULL if full else SMALL
    directories = [directory for directory, _num_genomes in collections]
    rows = [row for row in saved_rows(TABLE) if row["collection"] not in directories]  # keep the other collections
    for directory, num_genomes in collections:
        with tempfile.TemporaryDirectory() as work:
            for row in compare(ropebwt3, directory, num_genomes, Path(work)):
                rows.append({column: row[column] for column in COLUMNS})
        write_table(TABLE, rows)
    for row in rows:
        print(f"{row['collection']} {row['genomes']:>2}  {row['tool']:16s} {row['step']:46s} "
              f"{float(row['seconds']):7.2f} s  index {int(row['index_bytes']) / 1e6:8.1f} MB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ropebwt3", nargs="?", help="path to the ropebwt3 binary")
    parser.add_argument("--full", action="store_true", help="run the 4.6 Mb collections instead of the 100 kb one")
    # used by the script itself, for one step's index in a process of its own
    parser.add_argument("--ours", nargs="+", metavar="ARG", help="STEP GENOMES RESULT INDEX READS...")
    parser.add_argument("--ours-loaded", nargs="+", metavar="ARG", help="STEP INDEX RESULT READS...")
    args = parser.parse_args()
    if args.ours:
        ours(args.ours[0], args.ours[1], args.ours[2], args.ours[3], args.ours[4:])
    elif args.ours_loaded:
        ours_loaded(args.ours_loaded[0], args.ours_loaded[1], args.ours_loaded[2], args.ours_loaded[3:])
    elif args.ropebwt3:
        run(args.ropebwt3, args.full)
    else:
        parser.error("give the path to the ropebwt3 binary")
