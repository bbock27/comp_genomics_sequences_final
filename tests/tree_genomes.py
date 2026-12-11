"""Small genome collections with a known truth, for the tests.

simulate_tree_collection places genomes at the leaves of a balanced binary
tree of height H over a reference. Each branch carries variants (80% SNPs,
10% short insertions, 10% short deletions) at rate divergence / H, times a
factor drawn from [1 - variation, 1 + variation]; a genome has the variants of
every branch between the root and its leaf. pairwise_truth gives the true
distance of every pair from the variant logs. This is what is left of our
first simulator, which ALF replaced.
"""

import bisect
import math
from dataclasses import dataclass

from pangenome.data.seq import ALPHABET, random_sequence, rng_for

SNP_FRACTION, INSERTION_FRACTION = 0.8, 0.1  # the rest are deletions
MAX_INDEL = 10


@dataclass(frozen=True)
class Variant:
    """One difference from the reference: at ref_pos, the bases ``ref`` become
    ``alt`` ("" for the empty side of an indel; an insertion goes before ref_pos)."""

    ref_pos: int
    kind: str  # "SNP", "INS" or "DEL"
    ref: str
    alt: str

    @property
    def ref_end(self):
        return self.ref_pos + len(self.ref)


def _by_position(v):
    return v.ref_pos, v.ref_end


def _indel_length(rng):
    n = 1
    while n < MAX_INDEL and rng.random() < 0.5:
        n += 1
    return n


def mutate(reference, rng, divergence):
    """A mutated copy of ``reference`` and the list of variants applied."""
    length = len(reference)
    log_keep = math.log1p(-divergence)
    variants = []
    pos = 0
    while True:
        # the number of unchanged sites before the next variant is geometric
        pos += int(math.log1p(-rng.random()) / log_keep)
        if pos >= length:
            break
        x = rng.random()
        if x < SNP_FRACTION:
            ref = reference[pos]
            variants.append(Variant(pos, "SNP", ref, rng.choice([b for b in ALPHABET if b != ref])))
        elif x < SNP_FRACTION + INSERTION_FRACTION:
            variants.append(Variant(pos, "INS", "", random_sequence(rng, _indel_length(rng))))
        else:
            n = min(_indel_length(rng), length - pos)
            variants.append(Variant(pos, "DEL", reference[pos : pos + n], ""))
        pos = variants[-1].ref_end + 1  # one unchanged reference base between consecutive variants
    return apply_variants(reference, variants), variants


def apply_variants(reference, variants):
    """The copy that a list of variants, sorted by position, makes of the reference."""
    out = []
    last = 0
    for v in variants:
        out += [reference[last : v.ref_pos], v.alt]
        last = v.ref_end
    out.append(reference[last:])
    return "".join(out)


def _conflicts(v, starts, accepted):
    """True if v overlaps or touches a variant in the sorted list ``accepted``."""
    i = bisect.bisect_left(starts, v.ref_pos)
    if i > 0 and v.ref_pos < accepted[i - 1].ref_end + 1:
        return True
    return i < len(accepted) and accepted[i].ref_pos < v.ref_end + 1


def simulate_tree_collection(reference, copies, divergence, seed, height, variation):
    """Return (genomes, variant log of each) for up to 2**height genomes related
    by a balanced binary tree (see the module docstring).

    All variants are in reference coordinates. When a variant on a lower
    branch would overlap or touch one inherited from above, the lower one is
    dropped, so shared variants stay identical in every genome that inherits them.
    """
    node_cache = {}

    def node_variants(level, node):
        """Variants accumulated from the root down to this node, sorted."""
        if level == height:
            return []
        key = (level, node)
        if key not in node_cache:
            inherited = node_variants(level + 1, node >> 1)
            factor = rng_for(seed, "branch", divergence, height, level, node).uniform(1 - variation, 1 + variation)
            rng = rng_for(seed, "tree", divergence, height, level, node)
            _, own = mutate(reference, rng, divergence / height * factor)
            starts = [v.ref_pos for v in inherited]
            kept = [v for v in own if not _conflicts(v, starts, inherited)]
            node_cache[key] = sorted(inherited + kept, key=_by_position)
        return node_cache[key]

    logs = [node_variants(0, i) for i in range(copies)]
    return [apply_variants(reference, log) for log in logs], logs


def pairwise_truth(logs, reference_length):
    """[{genome_a, genome_b, distance}] for every pair. The distance is the number
    of variants only one of the two genomes carries, divided by the reference length."""
    keys = [{(v.ref_pos, v.ref, v.alt) for v in log} for log in logs]
    rows = []
    for a in range(len(logs)):
        for b in range(a + 1, len(logs)):
            rows.append({"genome_a": a, "genome_b": b, "distance": len(keys[a] ^ keys[b]) / reference_length})
    return rows
