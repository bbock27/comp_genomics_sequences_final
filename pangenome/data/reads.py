"""Reads sampled from a collection and the genomes each one really belongs to.

A read is a window of a genome, taken from either strand, with substitution
errors. Its true set is every genome that contains the error-free window on
either strand, since each of those is an equally correct answer to "which
genome is this read from".

The true sets come from exact_presence, a brute-force check that uses
neither index. Each genome is scanned once for all patterns together. The
first bases of every pattern (up to 32, or the length of the shortest
pattern) are packed into a 2-bit k-mer, the anchor. Every position of the
genome whose k-mer is some pattern's anchor is then checked with a full
string comparison. Patterns must be ACGT strings.
"""

from dataclasses import dataclass

import numpy as np

from .seq import ALPHABET, packed_kmers, revcomp


def pick_window(genomes, rng, length):
    """Pick (genome, offset) uniformly over all windows of the given length."""
    weights = [max(len(g) - length + 1, 0) for g in genomes]
    if not any(weights):
        raise ValueError(f"no genome is at least {length} bases long")
    g = rng.choices(range(len(genomes)), weights=weights)[0] if len(genomes) > 1 else 0
    return g, rng.randrange(weights[g])


def substitute(seq, rng, rate):
    """Substitute each base independently with probability ``rate``."""
    if rate <= 0:
        return seq
    chars = list(seq)
    for i, c in enumerate(chars):
        if rng.random() < rate:
            chars[i] = rng.choice([b for b in ALPHABET if b != c])
    return "".join(chars)


def cut_reads(genomes, rng, num, length, error_rate):
    """Returns (reads, source genome of each, error-free forward-strand window
    of each). Half the reads are the reverse complement of their window."""
    reads, sources, windows = [], [], []
    for _ in range(num):
        g, offset = pick_window(genomes, rng, length)
        window = genomes[g][offset:offset + length]
        seq = revcomp(window) if rng.random() < 0.5 else window
        reads.append(substitute(seq, rng, error_rate))
        sources.append(g)
        windows.append(window)
    return reads, sources, windows


def true_sets(windows, genomes):
    """For each window, the genomes that contain it on either strand. The
    genomes are scanned twice, once for the windows and once for their
    reverse complements."""
    forward = exact_presence(windows, genomes)
    reverse = exact_presence([revcomp(w) for w in windows], genomes)
    return [sorted(set(f) | set(r)) for f, r in zip(forward, reverse)]


@dataclass
class ReadSet:
    """Reads with what is known about each.

    ids        one name per read
    sequences  the reads
    truth      {read id: (source genome, true set)}
    """

    ids: list[str]
    sequences: list[str]
    truth: dict[str, tuple[int, list[int]]]


def read_set(reads, sources, sets):
    ids = [f"r{i:06d}" for i in range(len(reads))]
    return ReadSet(ids, reads, dict(zip(ids, zip(sources, sets))))


def sample_read_set(genomes, rng, num, length, error_rate):
    """Sample num reads from the genomes, with their truth."""
    reads, sources, windows = cut_reads(genomes, rng, num, length, error_rate)
    return read_set(reads, sources, true_sets(windows, genomes))


# ---------------------------------------------------------------- on disk

def exact_presence(patterns, genomes):
    """For each pattern, the sorted list of genome indices that contain it."""
    anchor = min(32, min(len(p) for p in patterns))

    by_anchor = {}
    for pi, p in enumerate(patterns):
        by_anchor.setdefault(int(packed_kmers(p[:anchor], anchor)[0]), []).append(pi)
    keys = np.fromiter(by_anchor.keys(), dtype=np.uint64, count=len(by_anchor))

    found = [set() for _ in patterns]
    for gi, g in enumerate(genomes):
        kmers = packed_kmers(g, anchor)
        hits = np.nonzero(np.isin(kmers, keys))[0]
        for pos, key in zip(hits.tolist(), kmers[hits].tolist()):
            for pi in by_anchor[key]:
                if gi not in found[pi] and g.startswith(patterns[pi], pos):
                    found[pi].add(gi)
    return [sorted(s) for s in found]
