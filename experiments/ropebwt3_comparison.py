"""This project's BWT index against ropebwt3 (https://github.com/lh3/ropebwt3) on the same genomes.

    python -m experiments.ropebwt3_comparison run --ropebwt3 /path/to/ropebwt3
    python -m experiments.ropebwt3_comparison run --ropebwt3 /path/to/ropebwt3 --full   # also 4.6 Mb genomes
    python -m experiments.ropebwt3_comparison run --ropebwt3 /path/to/ropebwt3 --steps baseline sais32

Our index exists in several steps (pangenome.bwt.index), each one change on
top of the one before. Every step is measured the same way, so the table
shows what each change bought; --steps picks which ones to run.

ropebwt3 is not part of this project: clone it, run make, and pass the binary.

Both tools index the same sequences: every genome and its reverse complement,
each with its own terminator, in the same order. For each collection the
script

    checks    that the two BWTs are the same string, character for character
    build     times index construction and records peak memory
    size      compares what each tool keeps: ropebwt3's run-length encoded
              .fmd file against this project's arrays in memory
    search    times exact matching of the same reads, and checks that both
              tools count the same number of occurrences of every error-free
              read

What is and is not the same job
    build   ours = BWT + document array (which genome each row belongs to) +
            occ checkpoints. ropebwt3 = BWT only, run-length encoded. Finding
            the genome of a match in ropebwt3 needs a sampled suffix array
            (ropebwt3 ssa), which is not built here.
    search  ours = assign(): greedy exact pieces of at least 20 bases, and
            the genomes of each piece. ropebwt3 = mem -l20: all maximal exact
            matches of at least 20 bases and how often each occurs, without
            positions or genomes. ropebwt3's time includes loading its index
            from disk; ours excludes building the index. For a step that
            can save its index there is a second measurement, "loaded index":
            a new process loads the file and searches, which is the
            like-for-like case. Its peak memory is what a session that only
            assigns reads needs.

Each of our measurements runs in its own Python process; the time is taken
inside it, after numba has compiled, and peak memory is that process's peak
resident memory. ropebwt3 is timed as a whole process. One run each.

ropebwt3 reads one sequence per line, so the genomes are written that way to
a temporary directory (ALF's own files have one record per locus and are not
changed).

Output: results/ropebwt3_comparison/steps.tsv
(comparison.tsv there is the first run, baseline only, before the steps existed.)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from .common import log, rss_bytes, run_process, write_table

OUT = Path("results/ropebwt3_comparison")
MIN_LENGTH = 20
ERROR_RATES = [0.0, 0.01]
COLLECTIONS = {  # scale -> [(directory, number of genomes)]
    "small": [("data/alf_small/d0.01", 16)],
    "full": [("data/alf/d0.01", 4), ("data/alf/d0.01", 8), ("data/alf/d0.01", 16)],
}
COLUMNS = ["collection", "genomes", "bases_indexed", "runs", "bwt_identical", "counts_identical", "tool", "step",
           "threads", "seconds", "peak_rss_bytes", "index_bytes", "host"]


def read_lines(path: Path) -> list[str]:
    return path.read_text().split()


# --------------------------------------------------------------------------
# this project's index, in a process of its own
# --------------------------------------------------------------------------

def index_bytes(index) -> dict:
    if hasattr(index, "sizes"):  # a step that does not keep the plain BWT
        sizes = index.sizes()
    else:
        sizes = {"bwt_bytes": int(index.bwt.nbytes), "doc_bytes": int(index.doc.nbytes),
                 "occ_bytes": int(index.occ.nbytes)}
    sizes["index_bytes"] = sum(sizes.values()) + int(index.first.nbytes)
    return sizes


def time_searches(index, read_files: list[str]) -> list[float]:
    seconds = []
    for path in read_files:
        reads = read_lines(Path(path))
        start = time.perf_counter()
        index.assign(reads, MIN_LENGTH)
        seconds.append(time.perf_counter() - start)
    return seconds


def self_rss() -> int:
    return rss_bytes(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def warm_up(cls):
    """Compile the numba loops for this step's array types before timing."""
    warm = cls.build(["ACGTACGTTGCA", "ACGTTCGTTGCA"])
    warm.assign(["ACGTACGTTGCA"], 4)
    warm.count("ACGT")
    return warm


def ours(step: str, genomes_file: str, result_file: str, index_file: str, read_files: list[str]) -> None:
    """Build one step's index and search with it. Steps that can save their
    index also write it to index_file."""
    from pangenome.bwt.text import SYMBOLS, count_runs
    from pangenome.bwt.index import index_class

    cls = index_class(step)
    warm_up(cls)
    genomes = read_lines(Path(genomes_file))
    start = time.perf_counter()
    index = cls.build(genomes)
    build_seconds = time.perf_counter() - start
    result = {"build_seconds": build_seconds, "build_rss": self_rss(), "symbols": int(index.first[-1])}
    result.update(index_bytes(index))
    result["search_seconds"] = time_searches(index, read_files)
    result["counts"] = [index.count(read) for read in read_lines(Path(read_files[0]))]
    result["total_rss"] = self_rss()
    if hasattr(index, "save"):
        start = time.perf_counter()
        saved = index.save(index_file)
        result["save_seconds"] = time.perf_counter() - start
        result["saved_file"] = str(saved)
        result["file_bytes"] = saved.stat().st_size
    # last, after every memory reading: a step without a plain BWT decodes it here
    bwt = index.bwt
    letters = np.frombuffer(SYMBOLS.encode(), dtype=np.uint8)
    result["runs"] = count_runs(bwt)
    result["sha256"] = hashlib.sha256(letters[bwt].tobytes()).hexdigest()
    Path(result_file).write_text(json.dumps(result))


def ours_loaded(step: str, index_file: str, result_file: str, read_files: list[str]) -> None:
    """Load a saved index and search with it: what a later session costs."""
    from pangenome.bwt.index import index_class

    cls = index_class(step)
    warm_up(cls)
    start = time.perf_counter()
    index = cls.load(index_file)
    result = {"load_seconds": time.perf_counter() - start}
    result["search_seconds"] = time_searches(index, read_files)
    result["counts"] = [index.count(read) for read in read_lines(Path(read_files[0]))]
    result["total_rss"] = self_rss()
    Path(result_file).write_text(json.dumps(result))


# --------------------------------------------------------------------------
# the comparison
# --------------------------------------------------------------------------

def whole_read_counts(mem_output: Path, num_reads: int, read_length: int) -> list[int]:
    """Occurrences of each whole read, from ropebwt3 mem output (name, start, end, count)."""
    counts = [0] * num_reads
    for line in mem_output.read_text().splitlines():
        name, start, end, count = line.split("\t")[:4]
        if int(start) == 0 and int(end) == read_length:
            counts[int(name[3:]) - 1] = int(count)  # ropebwt3 names line i "seqi", from 1
    return counts


def compare(ropebwt3: str, directory: str, num_genomes: int, threads: int, steps: list[str], work: Path) -> list[dict]:
    from experiments.read_assignment import READ_LENGTH, sample
    from sequences.collection import read_genomes

    genomes = read_genomes(directory, num_genomes)
    genomes_file = work / "genomes.txt"
    genomes_file.write_text("\n".join(genomes) + "\n")
    read_files = []
    for rate in ERROR_RATES:
        reads, _truth = sample(genomes, rate, "ropebwt3_comparison")
        read_files.append(str(work / f"reads_e{rate:g}.txt"))
        Path(read_files[-1]).write_text("\n".join(reads) + "\n")
    num_reads = len(reads)
    del genomes
    search_steps = [f"search {num_reads} reads, {rate:.0%} errors" for rate in ERROR_RATES]

    # ropebwt3: the reference every step is compared with
    fmd = work / "index.fmd"
    builds = []
    for t in sorted({1, threads}):
        builds.append((t,) + run_process([ropebwt3, "build", "-t", str(t), "-d", "-o", str(fmd), "-L",
                                          str(genomes_file)]))
    plain = work / "bwt.txt"
    run_process([ropebwt3, "build", "-t", str(threads), "-o", str(plain), "-L", str(genomes_file)])
    theirs = plain.read_bytes().replace(b"\n", b"")
    their_length, their_sha = len(theirs), hashlib.sha256(theirs).hexdigest()
    del theirs
    plain.unlink()
    searches = []
    their_counts = []
    for i, path in enumerate(read_files):
        output = work / f"mem_{i}.tsv"
        with open(output, "w") as fh:
            searches.append(run_process([ropebwt3, "mem", "-t", "1", "-l", str(MIN_LENGTH), "-L", str(fmd), path],
                                        stdout=fh))
        if i == 0:
            their_counts = whole_read_counts(output, num_reads, READ_LENGTH)

    rows = []
    base = {"collection": directory, "genomes": num_genomes, "host": platform.node()}
    for name in steps:
        result_file = work / "ours.json"
        index_file = work / "ours_index"
        module = [sys.executable, "-m", "experiments.ropebwt3_comparison"]
        run_process(module + ["ours", name, str(genomes_file), str(result_file), str(index_file)] + read_files)
        mine = json.loads(result_file.read_text())
        same_bwt = their_length == mine["symbols"] and their_sha == mine["sha256"]
        same_counts = their_counts == mine["counts"]
        mine_base = dict(base, bases_indexed=mine["symbols"], runs=mine["runs"], tool=f"ours:{name}", threads=1,
                         bwt_identical=same_bwt, counts_identical=same_counts)
        rows.append(dict(mine_base, step="build", seconds=f"{mine['build_seconds']:.2f}",
                         peak_rss_bytes=mine["build_rss"], index_bytes=mine["index_bytes"]))
        for i, step in enumerate(search_steps):
            rows.append(dict(mine_base, step=step, seconds=f"{mine['search_seconds'][i]:.3f}",
                             peak_rss_bytes=mine["total_rss"], index_bytes=mine["index_bytes"]))
        log(f"{directory} n={num_genomes} {name}: BWT {mine['bwt_bytes'] / 1e6:.1f} MB, document array "
            f"{mine['doc_bytes'] / 1e6:.1f} MB, occ checkpoints {mine['occ_bytes'] / 1e6:.1f} MB; "
            f"BWT identical to ropebwt3: {same_bwt}, counts identical: {same_counts}")
        if "saved_file" in mine:
            loaded_file = work / "ours_loaded.json"
            run_seconds, _rss = run_process(module + ["ours-loaded", name, mine["saved_file"], str(loaded_file)]
                                            + read_files)
            loaded = json.loads(loaded_file.read_text())
            same_loaded = their_counts == loaded["counts"]
            file_base = dict(mine_base, counts_identical=same_loaded, index_bytes=mine["file_bytes"])
            rows.append(dict(file_base, step="save", seconds=f"{mine['save_seconds']:.2f}",
                             peak_rss_bytes=mine["total_rss"]))
            rows.append(dict(file_base, step="load", seconds=f"{loaded['load_seconds']:.2f}",
                             peak_rss_bytes=loaded["total_rss"]))
            for i, step in enumerate(search_steps):
                rows.append(dict(file_base, step=f"{step}, loaded index", peak_rss_bytes=loaded["total_rss"],
                                 seconds=f"{loaded['search_seconds'][i]:.3f}"))
            Path(mine["saved_file"]).unlink()
    symbols = rows[0]["bases_indexed"] if rows else their_length
    runs = rows[0]["runs"] if rows else ""
    theirs_base = dict(base, bases_indexed=symbols, runs=runs, tool="ropebwt3", bwt_identical="", counts_identical="",
                       index_bytes=fmd.stat().st_size)
    for t, seconds, rss in builds:
        rows.append(dict(theirs_base, step="build", threads=t, seconds=f"{seconds:.2f}", peak_rss_bytes=rss))
    for i, step in enumerate(search_steps):
        rows.append(dict(theirs_base, step=f"{step}, loaded index", threads=1, seconds=f"{searches[i][0]:.3f}",
                         peak_rss_bytes=searches[i][1]))
    for row in rows:
        log(f"  {row['tool']:16s} {row['step']:46s} t{row['threads']}  {float(row['seconds']):7.2f} s  "
            f"{int(row['peak_rss_bytes']) / 1e6:7.0f} MB peak  index {int(row['index_bytes']) / 1e6:8.1f} MB")
    return rows


def run(ropebwt3: str, scales: list[str], threads: int, steps: list[str], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for scale in scales:
        for directory, num_genomes in COLLECTIONS[scale]:
            with tempfile.TemporaryDirectory(prefix="ropebwt3_comparison_") as work:
                rows += compare(ropebwt3, directory, num_genomes, threads, steps, Path(work))
            write_table(out, COLUMNS, rows)
    log(f"wrote {out}")


def main(argv: list[str] | None = None) -> int:
    from pangenome.bwt.index import STEPS

    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "ours":  # internal: build and search with one step's index
        ours(argv[1], argv[2], argv[3], argv[4], argv[5:])
        return 0
    if argv and argv[0] == "ours-loaded":  # internal: load a saved index and search
        ours_loaded(argv[1], argv[2], argv[3], argv[4:])
        return 0
    parser = argparse.ArgumentParser(prog="python -m experiments.ropebwt3_comparison", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run"])
    parser.add_argument("--ropebwt3", required=True, help="path to the ropebwt3 binary")
    parser.add_argument("--full", action="store_true", help="also run the full-size collections")
    parser.add_argument("--threads", type=int, default=4, help="threads for ropebwt3's multi-threaded build (default 4)")
    parser.add_argument("--steps", nargs="+", choices=list(STEPS), default=list(STEPS),
                        help="which steps of pangenome.bwt.index to measure (default: all)")
    parser.add_argument("--out", default=str(OUT / "steps.tsv"), help=f"table to write (default {OUT / 'steps.tsv'})")
    args = parser.parse_args(argv)
    run(args.ropebwt3, ["small", "full"] if args.full else ["small"], args.threads, args.steps, Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
