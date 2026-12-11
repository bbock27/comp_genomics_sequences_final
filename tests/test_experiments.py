"""Tests for the scoring the experiments do themselves. Run: python -m pytest"""

import random

import numpy as np
import pytest

from experiments import real_genomes
from experiments.helpers import METHODS, assignment_rows, build_index, reads_of_genome, score_held_out, write_table
from pangenome.data.seq import random_sequence, revcomp
from shared import mutated


def test_error_free_reads_of_unrelated_genomes_get_exactly_their_genome():
    rng = random.Random(3)
    genomes = [random_sequence(rng, 4000), random_sequence(rng, 4000), random_sequence(rng, 4000)]
    rows = assignment_rows(genomes, "test", [0.0], 100)
    assert [row["method"] for row in rows] == METHODS
    for row in rows:
        assert row["exact_set"] == 1.0 and row["source_found"] == 1.0 and row["unassigned"] == 0


def test_score_of_reads_going_to_the_nearest_genomes():
    distance = np.array([0.30, 0.10, 0.20, 0.10])  # genomes 1 and 3 are the nearest
    assigned = [[1]] * 5 + [[1, 3]] * 2 + [[2]] * 2 + [[]]
    score = score_held_out(assigned, distance)
    assert score["nearest"] == [1, 3]
    assert score["top"] == 1 and score["top_is_nearest"]
    assert score["reads_with_nearest"] == 0.7
    assert score["unassigned"] == 1
    assert score["mean_set_size"] == pytest.approx(11 / 9)
    assert score["spearman"] > 0.5  # shares 0, 6, 2, 1 (a read in two genomes counts half for each) against distances 0.3, 0.1, 0.2, 0.1


def test_score_when_reads_go_to_the_wrong_genome():
    score = score_held_out([[0]] * 4, np.array([0.5, 0.1, 0.2]))
    assert not score["top_is_nearest"] and score["reads_with_nearest"] == 0
    assert score["spearman"] < 0
    assert score_held_out([[]] * 3, np.array([0.5, 0.1]))["top_is_nearest"] is False


def test_both_methods_send_reads_of_a_left_out_genome_to_its_closest_relative():
    rng = random.Random(9)
    base = random_sequence(rng, 6000)
    close, far = mutated(rng, base, 0.01), mutated(rng, base, 0.08)
    left_out = mutated(rng, close, 0.005)
    reads = reads_of_genome(left_out, 0.0, "test", 300)
    assert all(read in left_out or revcomp(read) in left_out for read in reads)
    for method in METHODS:
        assigned = build_index(method, [far, close]).assign(reads)
        score = score_held_out(assigned, np.array([0.08, 0.005]))
        assert score["top"] == 1 and score["top_is_nearest"]
        assert score["reads_with_nearest"] > 0.9


def test_reference_distances_from_the_skani_table(tmp_path, monkeypatch):
    monkeypatch.setattr(real_genomes, "OUT", tmp_path)
    with pytest.raises(SystemExit):
        real_genomes.reference_distances(3)  # no table yet
    write_table(tmp_path / "reference.tsv", [
        {"genome_a": "g000", "genome_b": "g001", "ani": 98.5, "aligned_a": 90, "aligned_b": 80},
        {"genome_a": "g000", "genome_b": "g002", "ani": 97, "aligned_a": 70, "aligned_b": 70},
        {"genome_a": "g001", "genome_b": "g002", "ani": 99, "aligned_a": 95, "aligned_b": 85}])
    identity, content = real_genomes.reference_distances(3)
    assert identity[0, 1] == identity[1, 0] == pytest.approx(1.5)
    assert content[0, 1] == pytest.approx(15) and content[1, 2] == pytest.approx(10)
    assert np.all(np.diag(identity) == 0)
    with pytest.raises(SystemExit):
        real_genomes.reference_distances(4)  # a pair is missing
