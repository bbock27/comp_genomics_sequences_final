"""Time and memory of the three BWT builders on collections that share more or less sequence.

    python -m experiments.bwt_construction          # 100 kb collections, about a minute
    python -m experiments.bwt_construction --full   # 4.6 Mb genomes

The three builders in pangenome.bwt.construction (prefix_doubling, sais,
insertion) build the BWT of the same collections, each genome with its reverse
complement:

    unrelated   16 random genomes of 100 kb
    0.1%, 1%    16 ALF genomes of 100 kb at that divergence (data/alf_small)
    identical   16 copies of one of those genomes
    full 1%     the first 4 and all 16 ALF genomes of 4.6 Mb at 1% divergence (data/alf)
    full 0.1%   all 16 ALF genomes of 4.6 Mb at 0.1% divergence

The collections differ in how much the genomes have in common, and that is
what separates the builders. prefix_doubling is skipped on the two full
collections of 16 genomes because it needs too much memory.

Each builder is called in a process of its own so that its peak memory can be read. The
time is taken inside that process after numba has compiled, so it covers the
build only. A build that takes more than TIME_LIMIT (300 s) is reported as
over the limit, and a process still running after TIME_LIMIT + 30 s is killed.
Every builder uses one core and is run once.

Writes results/bwt_construction/construction.tsv. A run replaces the rows of
the collections it ran and keeps the others, so --full keeps the 100 kb rows.

    symbols          length of the BWT (both strands, with terminators)
    seconds          the build
    peak_rss_bytes   peak resident memory of the build process, which includes
                     Python, numba and the genome strings
    same_as_sais     whether the BWT and document array are the same as the
                     ones from SA-IS (compared by sha256)
"""

import argparse
import hashlib
import multiprocessing
import platform
import tempfile
import time
from pathlib import Path

import numpy as np

from pangenome.data.collection import read_genomes
from pangenome.data.seq import random_genomes
from pangenome.bwt.construction import BUILDERS, bwt_prefix_doubling, bwt_sais, builder_name, construct_from_genomes

from .helpers import SEED, peak_memory, saved_rows, write_table

TABLE = "results/bwt_construction/construction.tsv"
TIME_LIMIT = 300  # seconds
REFERENCE = bwt_sais


def small_collections():
    """Returns [(label, genomes, builders to skip)]."""
    related = read_genomes("data/alf_small/d0.01", 16)
    return [("unrelated", random_genomes(100_000, 16, SEED), []),
            ("0.1%", read_genomes("data/alf_small/d0.001", 16), []),
            ("1%", related, []),
            ("identical", related[:1] * 16, [])]


def full_collections():
    # prefix doubling keeps several 64-bit arrays per character, too much for 16 GB at 149 M characters,
    # so it only runs on the 4 genomes
    return [("full 1%", read_genomes("data/alf/d0.01", 4), []),
            ("full 1%", read_genomes("data/alf/d0.01", 16), [bwt_prefix_doubling]),
            ("full 0.1%", read_genomes("data/alf/d0.001", 16), [bwt_prefix_doubling])]


def build_once(builder, genomes_file, results):
    """Runs in the child process. Build once and send back the time, the peak
    memory and a hash of the BWT and document array."""
    construct_from_genomes(["ACGTACGTTGCA", "ACGTTCGTTGCA", "TTGACA"], True, builder)  # numba compiles here
    genomes = Path(genomes_file).read_text().split()
    start = time.perf_counter()
    built = construct_from_genomes(genomes, True, builder)
    seconds = time.perf_counter() - start
    digest = hashlib.sha256(built.bwt.tobytes())
    digest.update(built.doc.astype(np.int64).tobytes())
    result = {"seconds": seconds, "peak_rss_bytes": peak_memory(), "symbols": len(built.bwt),
              "sha256": digest.hexdigest()}
    results.send(result)


def measure(builder, genomes_file):
    """Call one builder in a new process, so that its peak memory is its own.
    Returns what build_once sent, "over" if it was stopped for running too
    long, or "failed" if the process ended without a result."""
    fresh = multiprocessing.get_context("spawn")  # a new interpreter, not a copy of this one
    receive, send = fresh.Pipe(duplex=False)
    process = fresh.Process(target=build_once, args=(builder, genomes_file, send))
    process.start()
    send.close()
    result = "failed"
    if receive.poll(TIME_LIMIT + 30):  # the limit is on the build, so allow for start-up
        try:
            result = receive.recv()
        except EOFError:  # the process ended without sending
            pass
    elif process.is_alive():
        result = "over"
        process.kill()
    process.join()
    return result


def run(full):
    collections = full_collections() if full else small_collections()
    labels = [label for label, _genomes, _left_out in collections]
    rows = [row for row in saved_rows(TABLE) if row["collection"] not in labels]  # keep the other collections
    builders = [REFERENCE] + [b for b in BUILDERS if b is not REFERENCE]  # the reference goes first
    for label, genomes, left_out in collections:
        with tempfile.TemporaryDirectory() as work:
            genomes_file = Path(work) / "genomes.txt"
            genomes_file.write_text("\n".join(genomes) + "\n")
            reference_sha = None
            for builder in builders:
                if builder in left_out:
                    continue
                row = {"collection": label, "genomes": len(genomes), "symbols": "", "builder": builder_name(builder),
                       "status": "", "seconds": "", "peak_rss_bytes": "", "same_as_sais": "",
                       "threads": "", "host": platform.node(), "sha256": ""}
                result = measure(builder, genomes_file)
                if result == "over":
                    row["status"] = f"over {TIME_LIMIT} s"
                elif result == "failed":
                    row["status"] = "failed"
                else:
                    if builder is REFERENCE:
                        reference_sha = result["sha256"]
                    row.update(result)
                    row["status"] = "ok" if result["seconds"] <= TIME_LIMIT else f"over {TIME_LIMIT} s"
                    row["seconds"] = round(result["seconds"], 2)
                    row["same_as_sais"] = result["sha256"] == reference_sha if reference_sha else ""
                    row["threads"] = 1
                rows.append(row)
                print(f"{label:10s} {len(genomes):2d} genomes  {builder_name(builder):16s} {row['status']:10s} "
                      f"{row['seconds']} s  same BWT: {row['same_as_sais']}", flush=True)
                write_table(TABLE, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="run the 4.6 Mb collections instead of the 100 kb ones")
    run(parser.parse_args().full)
