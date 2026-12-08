"""From run counts to the reported measures, and the files they are written to."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sequences.collection import genome_name

from ...scoring import write_matrix


def measures(runs: np.ndarray, genomes: list[str], both_strands: bool = False) -> dict:
    """Turn a matrix of run counts (pairs off the diagonal, single genomes on
    it) into lengths, r/n, and normalised distance. both_strands says whether
    the runs were counted with reverse complements indexed (twice the text)."""
    length = np.array([len(g) + 1 for g in genomes], dtype=np.int64)  # with terminator
    if both_strands:
        length *= 2
    n = length[:, None] + length[None, :]
    np.fill_diagonal(n, length)
    own = np.diag(runs)
    distance = (runs - np.maximum.outer(own, own)) / np.minimum.outer(own, own)
    np.fill_diagonal(distance, 0.0)
    return {"runs": runs, "n": n, "r_over_n": runs / n, "n_over_r": n / runs, "distance": distance,
            "both_strands": both_strands}


def write_results(out: Path, res: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    d = len(res["runs"])
    names = [genome_name(i) for i in range(d)]
    with open(out / "pairs.tsv", "w") as fh:
        fh.write("genome_a\tgenome_b\tn\tr\tr_over_n\tn_over_r\tr_a\tr_b\tdistance\n")
        for a in range(d):
            for b in range(a + 1, d):
                fh.write(f"{names[a]}\t{names[b]}\t{res['n'][a, b]}\t{res['runs'][a, b]}\t{res['r_over_n'][a, b]:.6g}\t"
                         f"{res['n_over_r'][a, b]:.6g}\t"
                         f"{res['runs'][a, a]}\t{res['runs'][b, b]}\t{res['distance'][a, b]:.6g}\n")
    for key in ("r_over_n", "distance"):
        write_matrix(out / f"{key}_matrix.tsv", res[key])
