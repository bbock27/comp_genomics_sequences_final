"""Time and peak memory of building the de Bruijn graph at full size.

    python pangenome/debruijn_memory.py     # needs 28 GB for the 50 real genomes

Each collection is built in a process of its own, because peak memory is read
for the whole process. Writes pangenome/results/debruijn_memory/memory.tsv.
"""

import argparse
import json
import subprocess
import sys
import time

import debruijn
from data import load_collection, peak_memory, write_table

TABLE = "pangenome/results/debruijn_memory/memory.tsv"
COLLECTIONS = [("data/alf/d0.01", 16), ("data/alf/d0.001", 16), ("data/real/ecoli", 16), ("data/real/ecoli", 50)]


# Build the graph of the first `count` genomes of one collection. Returns its row of the table.
def measure(folder, count):
    genomes = load_collection(folder, count)
    start = time.perf_counter()
    graph = debruijn.build_graph(genomes)
    seconds = time.perf_counter() - start
    return {"collection": folder, "genomes": count, "nodes": len(graph.colors),
            "build_seconds": round(seconds, 1), "peak_rss_bytes": peak_memory()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Time and peak memory of building the graph at full size.")
    parser.add_argument("--collection", nargs=2, metavar=("FOLDER", "GENOMES"),
                        help="measure this one collection and print its row (the script calls itself)")
    args = parser.parse_args()
    if args.collection:
        print(json.dumps(measure(args.collection[0], int(args.collection[1]))))
    else:
        rows = []
        for folder, count in COLLECTIONS:
            command = [sys.executable, __file__, "--collection", folder, str(count)]
            rows.append(json.loads(subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True).stdout))
            write_table(TABLE, rows)
            print(rows[-1], flush=True)
