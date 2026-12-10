"""Tests for the scoring of experiments.held_out_reads. Run: python -m pytest"""

import random

import numpy as np

from experiments.held_out_reads import METHODS, sample, score
from sequences.seq import random_sequence, revcomp


def test_score_of_reads_going_to_the_nearest_genomes():
    distance = np.array([0.30, 0.10, 0.20, 0.10])  # genomes 1 and 3 are the nearest
    assigned = [[1]] * 5 + [[1, 3]] * 2 + [[2]] * 2 + [[]]
    result = score(assigned, distance)
    assert result["nearest"] == [1, 3]
    assert result["top"] == 1 and result["top_is_nearest"]
    assert result["reads_with_nearest"] == 0.7
    assert result["unassigned"] == 1
    assert abs(result["mean_set_size"] - 11 / 9) < 1e-12
    assert result["spearman"] > 0.5  # shares 0, 6, 2, 1 against distances 0.3, 0.1, 0.2, 0.1


def test_score_when_reads_go_to_the_wrong_genome():
    result = score([[0]] * 4, np.array([0.5, 0.1, 0.2]))
    assert not result["top_is_nearest"] and result["reads_with_nearest"] == 0
    assert result["spearman"] < 0
    assert score([[]] * 3, np.array([0.5, 0.1]))["top_is_nearest"] is False


def test_both_methods_send_reads_of_a_left_out_genome_to_its_closest_relative():
    rng = random.Random(9)
    base = random_sequence(rng, 6000)

    def mutated(sequence, rate):
        return "".join(c if rng.random() > rate else rng.choice("ACGT") for c in sequence)

    close, far = mutated(base, 0.01), mutated(base, 0.08)
    left_out = mutated(close, 0.005)
    reads = sample(left_out, 0.0, "test")[:300]
    assert all(read in left_out or revcomp(read) in left_out for read in reads)
    for _color, _name, build, assign in METHODS.values():
        result = score(assign(build([far, close]), reads), np.array([0.08, 0.005]))
        assert result["top"] == 1 and result["top_is_nearest"]
        assert result["reads_with_nearest"] > 0.9
