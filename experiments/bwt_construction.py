"""Which way of constructing the collection BWT works, and on what?

    python -m experiments.bwt_construction run            # 100 kb collections, a few minutes
    python -m experiments.bwt_construction run --full     # also 4.6 Mb genomes
    python -m experiments.bwt_construction run --builders sais32 merge --time-limit 60

Every builder in pangenome.bwt.construction builds the same BWT (genomes and
their reverse complements) of the same collections:

    unrelated   16 random genomes of 100 kb
    0.1%, 1%    16 ALF genomes of 100 kb at that root-to-leaf divergence
                (data/alf_small)
    identical   16 copies of one of those genomes
    full        the first 4 and all 16 ALF genomes of 4.6 Mb at 1% divergence
                (data/alf/d0.01), and all 16 at 0.1% (data/alf/d0.001)

The collections differ in how much the genomes have in common, which is what
separates the methods: some do not care, some get slower the more similar the
genomes are.

Each build runs in its own process. The time is taken inside it, after numba
has compiled; peak memory is that process's peak resident memory. A build
that passes the time limit is stopped and recorded as such. The result is
compared with the 32-bit SA-IS's BWT and document array. One run each.

bucket_sort uses every core; the others use one.

Prefix-free parsing has two settings, the window length and how often a
window is a trigger. To try others, name them: --builders pfp:10:50 pfp:10:200

Output: results/bwt_construction/construction.tsv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from .alf_data import CONTROL, collection_genomes
from .common import log, read_records, write_table

OUT = Path("results/bwt_construction")
REFERENCE_BUILDER = "sais32"
COLLECTIONS = {  # scale -> [(label, directory, genomes, copies of the first genome instead, builders left out)]
    "small": [("unrelated", CONTROL, 16, False, []),
              ("0.1%", "data/alf_small/d0.001", 16, False, []),
              ("1%", "data/alf_small/d0.01", 16, False, []),
              ("identical", "data/alf_small/d0.01", 16, True, [])],
    # prefix doubling keeps several 64-bit arrays per character: too much for a 16 GB machine at 149 M characters
    "full": [("full 1%", "data/alf/d0.01", 4, False, []),
             ("full 1%", "data/alf/d0.01", 16, False, ["prefix_doubling"]),
             # the slow builders are left out here: they were over or near the time limit at 1% already
             ("full 0.1%", "data/alf/d0.001", 16, False, ["prefix_doubling", "merge"])],
}
COLUMNS = ["collection", "genomes", "symbols", "builder", "status", "seconds", "peak_rss_bytes", "same_as_sais32",
           "merge_passes", "detail", "threads", "host", "sha256"]


def one(name: str, genomes_file: str, result_file: str) -> None:
    """Build once with one builder and write what it cost (runs in its own process)."""
    import numba
    import numpy as np

    from pangenome.bwt.construction import builder
    from pangenome.bwt.construction.merge import PASSES

    from pangenome.bwt.construction.pfp import STATS

    settings = [int(v) for v in name.split(":")[1:]]  # "pfp:W:P" sets the window and the modulus
    build = builder(name.split(":")[0])
    build(["ACGTACGTTGCA", "ACGTTCGTTGCA", "TTGACA"], True, *settings)  # compile the numba loops before timing
    genomes = Path(genomes_file).read_text().split()
    start = time.perf_counter()
    bwt, doc = build(genomes, True, *settings)
    seconds = time.perf_counter() - start
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    digest = hashlib.sha256(bwt.tobytes())
    digest.update(doc.astype(np.int64).tobytes())
    result = {"seconds": seconds, "peak_rss": maxrss if sys.platform == "darwin" else maxrss * 1024,
              "symbols": int(len(bwt)), "sha256": digest.hexdigest(),
              "threads": numba.get_num_threads() if name == "bucket_sort" else 1,
              "merge_passes": max([p for _rows, p in PASSES], default=0) if name == "merge" else "",
              "detail": ""}
    if name.startswith("pfp"):
        result["detail"] = (f"parse {STATS['parse']} phrases, {STATS['phrases']} distinct, dictionary "
                            f"{STATS['dictionary']} characters")
    Path(result_file).write_text(json.dumps(result))


def measure(name: str, genomes_file: Path, work: Path, time_limit: float) -> dict | None:
    """Run one builder in a child process. None if it passed the time limit."""
    result_file = work / "result.json"
    result_file.unlink(missing_ok=True)
    process = subprocess.Popen([sys.executable, "-m", "experiments.bwt_construction", "one", name, str(genomes_file),
                                str(result_file)])
    try:
        status = process.wait(timeout=time_limit + 30)  # the limit is on the build; allow for start-up
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        return None
    if status != 0 or not result_file.exists():
        raise SystemExit(f"{name} failed with status {status}")
    return json.loads(result_file.read_text())


def read_rows(path: Path) -> list[dict]:
    return read_records(path)


def write_rows(path: Path, rows: list[dict]) -> None:
    write_table(path, COLUMNS, rows)


def run(scales: list[str], builders: list[str], time_limit: float, out: Path) -> None:
    rows = read_rows(out)
    done = {(r["collection"], r["genomes"], r["builder"]) for r in rows}
    for scale in scales:
        for label, directory, count, copies, left_out in COLLECTIONS[scale]:
            wanted = [b for b in builders if b not in left_out and (label, str(count), b) not in done]
            if not wanted:
                continue
            if (label, str(count), REFERENCE_BUILDER) not in done:  # the reference goes first, asked for or not
                wanted = [REFERENCE_BUILDER] + [b for b in wanted if b != REFERENCE_BUILDER]
            genomes = collection_genomes(directory, 2 if copies else count)
            if copies:
                genomes = genomes[:1] * count
            with tempfile.TemporaryDirectory(prefix="bwt_construction_") as tmp:
                work = Path(tmp)
                genomes_file = work / "genomes.txt"
                genomes_file.write_text("\n".join(genomes) + "\n")
                del genomes
                reference = None
                for row in rows:
                    if (row["collection"], row["genomes"], row["builder"]) == (label, str(count), REFERENCE_BUILDER):
                        reference = row.get("sha256")
                for name in wanted:
                    result = measure(name, genomes_file, work, time_limit)
                    row = {"collection": label, "genomes": count, "builder": name, "host": platform.node(),
                           "symbols": "", "seconds": "", "peak_rss_bytes": "", "same_as_sais32": "",
                           "merge_passes": "", "threads": "", "detail": ""}
                    if result is None or result["seconds"] > time_limit:
                        row["status"] = f"over {time_limit:g} s"
                        if result is not None:
                            row["seconds"] = f"{result['seconds']:.2f}"
                    else:
                        if name == REFERENCE_BUILDER:
                            reference = result["sha256"]
                        row.update(status="ok", symbols=result["symbols"], seconds=f"{result['seconds']:.2f}",
                                   peak_rss_bytes=result["peak_rss"], threads=result["threads"],
                                   merge_passes=result["merge_passes"], detail=result["detail"],
                                   same_as_sais32=result["sha256"] == reference)
                    row["sha256"] = "" if result is None else result["sha256"]
                    rows.append(row)
                    memory = f"{int(row['peak_rss_bytes']) / 1e6:7.0f} MB" if row["peak_rss_bytes"] else "         -"
                    log(f"{label:10s} n={count:<3d} {name:16s} {row['status']:12s} {row['seconds'] or '-':>8s} s  "
                        f"{memory}  same BWT: {row['same_as_sais32']}  "
                        + (f"passes {row['merge_passes']}" if row["merge_passes"] != "" else "") + row["detail"])
                    write_rows(out, rows)
    log(f"wrote {out}")


def main(argv: list[str] | None = None) -> int:
    from pangenome.bwt.construction import BUILDERS

    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "one":  # internal: one build in this process
        one(argv[1], argv[2], argv[3])
        return 0
    parser = argparse.ArgumentParser(prog="python -m experiments.bwt_construction", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run"])
    parser.add_argument("--full", action="store_true", help="also run the full-size collections")
    parser.add_argument("--builders", nargs="+", default=list(BUILDERS),
                        help=f"which builders to measure (default: all of {', '.join(BUILDERS)}). pfp:W:P runs "
                             "prefix-free parsing with window W and modulus P")
    parser.add_argument("--time-limit", type=float, default=300, help="seconds a build may take (default 300)")
    parser.add_argument("--out", default=str(OUT / "construction.tsv"),
                        help=f"table to write; rows already in it are kept (default {OUT / 'construction.tsv'})")
    args = parser.parse_args(argv)
    run(["small", "full"] if args.full else ["small"], args.builders, args.time_limit, Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
