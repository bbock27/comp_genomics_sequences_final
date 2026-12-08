"""Reads from an old-simulator collection: the shared sampler, plus the
reference coordinate of each read from the variant log."""

from __future__ import annotations

import random

from sequences.sampling import Read, write_reads  # noqa: F401
from sequences.sampling import sample_reads as sample_reads_plain

from .genomes import CoordMap, Variant


def sample_reads(
    genomes: list[str],
    rng: random.Random,
    num: int,
    length: int,
    error_rate: float = 0.0,
    both_strands: bool = False,
    logs: list[list[Variant]] | None = None,
) -> list[Read]:
    maps = [CoordMap(v) for v in logs] if logs and any(logs) else None
    return sample_reads_plain(genomes, rng, num, length, error_rate, both_strands, maps)
