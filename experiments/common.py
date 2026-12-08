"""What the experiment scripts share: progress messages, result tables (pandas), and
running something in its own process to time it and read its peak memory."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import pandas as pd


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def read_table(path: Path, missing: tuple[str, ...] = ()) -> pd.DataFrame:
    """A tab-separated table as a DataFrame with typed columns; empty if the
    file is not there. Empty cells, and cells equal to one of ``missing``,
    become NaN."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE, na_values=list(missing))


def read_records(path: Path) -> list[dict]:
    """The rows of a table as dictionaries holding every cell exactly as it
    was written (a string); [] if the file is not there. For runs that pick
    up where a saved table stops."""
    path = Path(path)
    if not path.exists():
        return []
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    return table.to_dict("records")


def write_table(path: Path, columns: list[str], rows) -> None:
    """Write rows as a tab-separated table. rows is a DataFrame, or a list of
    dictionaries keyed by column or of lists in column order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(rows, pd.DataFrame):
        table = rows[columns]
    else:
        values = [[row.get(c, "") for c in columns] if isinstance(row, dict) else list(row) for row in rows]
        table = pd.DataFrame(values, columns=columns, dtype=object)
    table.to_csv(path, sep="\t", index=False, quoting=csv.QUOTE_NONE, lineterminator="\n")


def measure(compute, *arguments) -> tuple[float, int]:
    """(seconds, peak bytes of working memory) of compute(*arguments): one
    timed run, then one run under tracemalloc, which slows the code it traces."""
    start = time.perf_counter()
    compute(*arguments)
    seconds = time.perf_counter() - start
    tracemalloc.start()
    compute(*arguments)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return seconds, peak


def rss_bytes(maxrss: int) -> int:
    """ru_maxrss in bytes: macOS reports bytes, Linux kilobytes."""
    return maxrss if sys.platform == "darwin" else maxrss * 1024


def run_process(command: list[str], stdout=None, quiet: bool = True) -> tuple[float, int]:
    """Run a command to completion. Returns (seconds, peak resident memory in
    bytes). quiet hides what it writes to standard error."""
    start = time.perf_counter()
    process = subprocess.Popen(command, stdout=stdout, stderr=subprocess.DEVNULL if quiet else None)
    _pid, status, usage = os.wait4(process.pid, 0)
    seconds = time.perf_counter() - start
    if status != 0:
        raise SystemExit(f"failed with status {status}: {' '.join(command)}")
    return seconds, rss_bytes(usage.ru_maxrss)
