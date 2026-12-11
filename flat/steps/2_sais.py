"""Step 2: build the BWT with SA-IS, the builder every index in the project uses.

    python flat/steps/2_sais.py          # 100 kb collections, a few seconds
    python flat/steps/2_sais.py --full   # 4 and 16 genomes of 4.6 Mb

Prefix doubling (step 1) gets slower the more the genomes have in common,
and similar genomes are the whole point of a pangenome. SA-IS (Nong, Zhang
and Chan 2011) builds the suffix array in time linear in the length of the
text without any comparison sort, so its time should not depend on how
similar the genomes are. The code is bwt.build_bwt in flat/bwt.py, where the
algorithm is explained; this script only measures it, on the same collections
as step 1 (each genome indexed with its reverse complement):

    unrelated   16 random genomes of 100 kb
    0.1%, 1%    16 ALF genomes of 100 kb at that divergence (data/alf_small)
    identical   16 copies of one of those genomes
    full ...    ALF genomes of 4.6 Mb (data/alf), only with --full

What SA-IS leaves open is memory: it holds the whole suffix array while it
works (see peak_rss_bytes with --full).

Every collection is measured in a process of its own (this script started
again with --collection NAME), so that the peak memory belongs to that build
alone. The time is taken after numba has compiled and covers the build only.
One core, one run.

Writes flat/results/steps/2_sais.tsv, one row per collection. A run replaces
the rows of the collections it ran and keeps the others.

    symbols          length of the BWT (both strands, with terminators)
    seconds          the build
    peak_rss_bytes   peak resident memory of the process right after the build,
                     which includes Python, numba and the genome strings
    sha256           of the BWT and document array; steps 1 and 3 compare
                     their own output with this
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # flat/, where bwt.py and data.py are

import bwt
from data import load_collection, peak_memory, random_genomes, saved_rows, write_table

TABLE = "flat/results/steps/2_sais.tsv"
SEED = 447
SMALL = ["unrelated", "0.1%", "1%", "identical"]
FULL = ["full 1%, 4 genomes", "full 1%, 16 genomes", "full 0.1%, 16 genomes"]
FOLDERS = {"0.1%": ("data/alf_small/d0.001", 16), "1%": ("data/alf_small/d0.01", 16),
           "full 1%, 4 genomes": ("data/alf/d0.01", 4), "full 1%, 8 genomes": ("data/alf/d0.01", 8),
           "full 1%, 16 genomes": ("data/alf/d0.01", 16), "full 0.1%, 16 genomes": ("data/alf/d0.001", 16)}
TINY = ["ACGTACGTTGCA", "ACGTTCGTTGCA", "TTGACA"]  # numba compiles on these before anything is timed


# ============================================================ measuring

def genomes_of(name):
    """The genomes of a collection, by its name in the table."""
    if name == "unrelated":
        return random_genomes(100_000, 16, SEED)
    if name == "identical":
        return load_collection("data/alf_small/d0.01", 1) * 16
    folder, count = FOLDERS[name]
    return load_collection(folder, count)


def digest(built, doc):
    """One sha256 of a BWT and its document array."""
    sha = hashlib.sha256(built.tobytes())
    sha.update(doc.astype(np.int64).tobytes())
    return sha.hexdigest()


def measure(name):
    """Build one collection once. Returns its row of the table."""
    bwt.build_bwt(TINY)
    genomes = genomes_of(name)
    start = time.perf_counter()
    built, doc = bwt.build_bwt(genomes)
    seconds = time.perf_counter() - start
    return {"collection": name, "genomes": len(genomes), "symbols": len(built), "seconds": round(seconds, 2),
            "peak_rss_bytes": peak_memory(), "sha256": digest(built, doc)}


def run(names):
    """Measure every collection in a process of its own and write the table."""
    rows = [row for row in saved_rows(TABLE) if row["collection"] not in names]  # keep the other collections
    for name in names:
        command = [sys.executable, __file__, *sys.argv[1:], "--collection", name]
        row = json.loads(subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True).stdout)
        rows.append(row)
        write_table(TABLE, rows)
        print(f"{name:22s} {row['genomes']:2d} genomes  {row['seconds']:7.2f} s  "
              f"peak {row['peak_rss_bytes'] / 1e6:6.0f} MB  sha256 {row['sha256'][:12]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Time and memory of SA-IS, the BWT builder in bwt.py.")
    parser.add_argument("--full", action="store_true", help="run the 4.6 Mb collections instead of the 100 kb ones")
    parser.add_argument("--collection", help="measure this one collection and print its row (the script calls itself)")
    args = parser.parse_args()
    if args.collection:
        print(json.dumps(measure(args.collection)))
    else:
        run(FULL if args.full else SMALL)
