"""Tests that the BWT index and the de Bruijn index both answer the two questions
(read assignment and genome distances), and that a BWT index gives the same
answers whichever builder and BWT store it uses. Run: python -m pytest"""

import random

import numpy as np
import pytest

from pangenome.data.seq import random_sequence, revcomp
from pangenome.bwt import BwtIndex, PlainBwtIndex, RunLengthBwtIndex
from pangenome.bwt.construction import bwt_insertion, bwt_sais
from pangenome.bwt.text import EncodedText
from pangenome.debruijn.index import DebruijnIndex
from shared import mutated


def build_index(kind, genomes, both_strands=True):
    if kind == "bwt":
        return RunLengthBwtIndex.build(genomes, both_strands)
    return DebruijnIndex.build(genomes, both_strands, k=21)


def family(seed=3, length=3000):
    """Two close relatives, a more distant one, and an unrelated genome."""
    rng = random.Random(seed)
    base = random_sequence(rng, length)
    return [base, mutated(rng, base, 0.01), mutated(rng, base, 0.06), random_sequence(rng, length)]


def windows(genomes, seed, count=40, length=100):
    """(source genome, read) pairs; every other read is from the minus strand."""
    rng = random.Random(seed)
    reads = []
    for i in range(count):
        g = rng.randrange(len(genomes))
        start = rng.randrange(len(genomes[g]) - length)
        read = genomes[g][start:start + length]
        reads.append((g, revcomp(read) if i % 2 else read))
    return reads


def test_both_indexes_answer_both_questions_alike():
    genomes = family()
    sampled = windows(genomes, 5)
    reads = [read for _, read in sampled] + [random_sequence(random.Random(77), 100), "ACG"]
    answers = {}
    for kind in ("bwt", "debruijn"):
        index = build_index(kind, genomes)
        assert (index.num_genomes, index.both_strands) == (4, True)
        assignment = index.assign(reads)
        votes, evidence = index.votes(reads)
        assert len(assignment) == len(reads)
        assert votes.shape == (len(reads), 4) and evidence.shape == (len(reads),)
        assert assignment[-2:] == [[], []]  # the unrelated read and the too-short read get no genome
        distances = index.distances()
        assert distances.shape == (4, 4)
        assert np.allclose(distances, distances.T)
        assert np.all(np.abs(np.diag(distances)) < 1e-9)
        answers[kind] = (assignment, distances)
    for kind, (assignment, distances) in answers.items():
        # a read goes to its source, and the 1% pair is closer than the 6% pair
        for (source, read), got in zip(sampled, assignment):
            assert source in got, kind
            wanted = [g for g, genome in enumerate(genomes) if read in genome or revcomp(read) in genome]
            assert set(wanted) <= set(got), kind
        assert distances[0, 1] < distances[0, 2] < distances[0, 3], kind
        assert distances[0, 3] > 0.9, kind
    same = sum(answers["bwt"][0][i] == answers["debruijn"][0][i] for i in range(len(sampled)))
    assert same >= len(sampled) - 2  # the reads are error-free, so both should name the genomes that contain the read


def test_forward_only_indexes_miss_the_minus_strand():
    genomes = family(8, 1500)
    read = revcomp(genomes[3][200:300])
    for kind in ("bwt", "debruijn"):
        assert build_index(kind, genomes).assign([read]) == [[3]], kind
        forward = build_index(kind, genomes, both_strands=False)
        assert forward.both_strands is False
        assert forward.assign([read]) == [[]], kind


@pytest.mark.parametrize("both_strands", [True, False])
def test_bwt_index_parts_are_interchangeable(both_strands):
    genomes = family(12, 1200) + ["A" * 400, "ACGT" * 150]
    genomes.append(genomes[1])  # an exact duplicate
    rng = random.Random(4)
    reads = [mutated(rng, read, 0.02) for _, read in windows(genomes[:4], 6, 60, 80)] + ["ACGTNNACGT", ""]
    patterns = [read[:18] for read in reads[:15]]
    reference = None
    for builder in (bwt_sais, bwt_insertion):  # a suffix sorter and a builder that never makes a suffix array
        for kind in (PlainBwtIndex, RunLengthBwtIndex):
            index = kind.build(genomes, both_strands, builder=builder)
            index.min_length = 12
            label = (builder.__name__, kind.__name__)
            assignment = (index.assign(reads),) + index.votes(reads)
            answer = (index.bwt, index.doc, assignment, [index.search(p) for p in patterns],
                      [index.genomes_with(p) for p in patterns], index.pairwise_runs())
            if reference is None:
                reference = answer
                continue
            assert np.array_equal(answer[0], reference[0]), label
            assert np.array_equal(answer[1], reference[1]), label
            assert assignment[0] == reference[2][0], label
            assert np.array_equal(assignment[1], reference[2][1]), label
            assert np.array_equal(assignment[2], reference[2][2]), label
            assert answer[3] == reference[3] and answer[4] == reference[4], label
            assert np.array_equal(answer[5], reference[5]), label
    assert any(reference[2][0])


@pytest.mark.parametrize("kind", [PlainBwtIndex, RunLengthBwtIndex])
def test_save_and_load_round_trip(tmp_path, kind):
    genomes = family(21, 1500)
    reads = [read for _, read in windows(genomes, 2, 30, 60)]
    built = kind.build(genomes)
    path = built.save(tmp_path / "index")
    assert path.suffix == ".npz" and path.exists()
    loaded = BwtIndex.load(path)
    assert type(loaded) is kind
    assert (loaded.num_genomes, loaded.both_strands) == (4, True)
    for got, expected in ((loaded.bwt, built.bwt), (loaded.doc, built.doc), (loaded.first, built.first)):
        assert np.array_equal(got, expected) and got.dtype == expected.dtype
    assert loaded.nbytes == built.nbytes
    assert loaded.assign(reads) == built.assign(reads)
    for got, expected in zip(loaded.votes(reads), built.votes(reads)):
        assert np.array_equal(got, expected)
    assert np.array_equal(loaded.distances(), built.distances())
    assert loaded.genomes_with(genomes[2][100:140]) == built.genomes_with(genomes[2][100:140])


@pytest.mark.parametrize("both_strands", [True, False])
def test_subset_of_an_encoded_text_is_the_text_of_those_genomes(both_strands):
    genomes = family(30, 300) + ["A", "ACGT" * 5]
    text = EncodedText.from_genomes(genomes, both_strands)
    assert (text.num_genomes, text.both_strands) == (6, both_strands)
    assert len(text.sym) == (2 if both_strands else 1) * sum(len(g) + 1 for g in genomes)
    for chosen in ([0], [4], [1, 3], [0, 5], [2, 3, 4], list(range(6))):
        part = text.subset(chosen)
        want = EncodedText.from_genomes([genomes[g] for g in chosen], both_strands)
        assert np.array_equal(part.sym, want.sym), chosen
        assert np.array_equal(part.sequence, want.sequence), chosen
        assert (part.num_genomes, part.both_strands) == (len(chosen), both_strands), chosen
        built, expected = bwt_sais(part), bwt_sais(want)
        assert np.array_equal(built.bwt, expected.bwt) and np.array_equal(built.doc, expected.doc), chosen
