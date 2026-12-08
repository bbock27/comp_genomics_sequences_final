"""Tests for the steps of the colored de Bruijn graph and its read assignment. Run: python -m pytest"""

import random
import tempfile
from pathlib import Path

import numpy as np
import pytest

from pangenome.colored_debruijn import STEPS, table_class
from pangenome.colored_debruijn.assign_reads import assign, main as assign_main
from pangenome.colored_debruijn.canonical import ColorTable, canonical
from pangenome.colored_debruijn.graph import build_graph
from pangenome.colored_debruijn.packed import PackedColorTable
from pangenome.colored_debruijn.similarity import similarity_debruijn
from pangenome.scoring import read_truth, score_reads
from sequences.sampling import add_truth, sample_reads, write_reads
from sequences.seq import random_sequence, revcomp, write_fasta


def collection(rng, count=5, length=400, rate=0.03):
    base = random_sequence(rng, length)
    return [base] + ["".join(c if rng.random() > rate else rng.choice("ACGT") for c in base) for _ in range(count - 1)]


def brute_colors(genomes, k, both_strands):
    """Reference: every window of every genome, straight from the definition."""
    colors = {}
    for g, genome in enumerate(genomes):
        for i in range(len(genome) - k + 1):
            kmer = genome[i : i + k]
            if both_strands:
                kmer = min(kmer, revcomp(kmer))
            colors.setdefault(kmer, set()).add(g)
    return colors


def test_canonical():
    assert canonical("ACG") == canonical("CGT") == "ACG"
    assert canonical("ACGT") == "ACGT"  # its own reverse complement


@pytest.mark.parametrize("both_strands", [True, False])
def test_steps_hold_the_same_table(both_strands):
    rng = random.Random(5)
    for _ in range(25):
        k = rng.choice([1, 2, 3, 5, 8, 21, 31, 32])
        genomes = collection(rng, rng.randint(1, 6), rng.randint(1, 120))
        want = brute_colors(genomes, k, both_strands)
        patterns = {}
        for members in want.values():
            patterns[tuple(sorted(members))] = patterns.get(tuple(sorted(members)), 0) + 1
        for step in STEPS:
            table = table_class(step).build(genomes, k, both_strands)
            assert len(table) == len(want)
            assert table.patterns() == patterns
            for kmer, members in list(want.items())[:20]:
                assert table.genomes_with(kmer) == sorted(members)
                if both_strands:
                    assert table.genomes_with(revcomp(kmer)) == sorted(members)
            assert table.genomes_with("A" * k if "A" * k not in want else "") in ([], sorted(want.get("A" * k, [])))


def test_forward_dict_step_is_the_plain_graph():
    genomes = collection(random.Random(1))
    colors, edges = build_graph(genomes, 7)
    table = ColorTable.build(genomes, 7, both_strands=False)
    assert table.colors == colors and table.edges == edges
    assert table.num_edges == sum(len(t) for t in edges.values())


def test_packed_skips_windows_with_other_characters():
    table = PackedColorTable.build(["ACGTNACGA"], 3)
    assert len(table) == len(brute_colors(["ACGT", "ACGA"], 3, True))
    assert table.genomes_with("GTN") == []


def test_many_genomes_need_more_than_one_mask_word():
    rng = random.Random(3)
    genomes = collection(rng, 70, 60, 0.05)
    assert PackedColorTable.build(genomes, 9).patterns() == ColorTable.build(genomes, 9).patterns()


def test_similarity_is_the_same_for_every_step():
    genomes = collection(random.Random(8), 6, 600)
    for both_strands in (True, False):
        results = [similarity_debruijn(genomes, 15, both_strands, step) for step in STEPS]
        for key in ("shared", "union", "similarity"):
            assert np.array_equal(results[0][key], results[1][key])
    reversed_too = similarity_debruijn([genomes[0], revcomp(genomes[0])], 15)
    assert reversed_too["similarity"][0, 1] == 1.0  # the same genome, read from the other strand
    assert similarity_debruijn([genomes[0], revcomp(genomes[0])], 15, both_strands=False)["similarity"][0, 1] < 0.1


def test_votes_agree_between_steps_and_with_brute_force():
    rng = random.Random(11)
    genomes = collection(rng, 5, 500)
    k = 11
    reads = []
    for _ in range(60):
        g = rng.randrange(len(genomes))
        start = rng.randrange(len(genomes[g]) - 60)
        read = genomes[g][start : start + rng.randint(5, 60)]
        if rng.random() < 0.5:
            read = revcomp(read)
        if rng.random() < 0.4 and len(read) > 20:
            read = read[:10] + rng.choice("ACGT") + read[11:]
        reads.append(read)
    reads += [random_sequence(rng, 40), "ACG", "ACGTN" * 8]
    for both_strands in (True, False):
        want = brute_colors(genomes, k, both_strands)
        expected = np.zeros((len(reads), len(genomes)), dtype=np.int64)
        for i, read in enumerate(reads):
            for j in range(len(read) - k + 1):
                kmer = read[j : j + k]
                if both_strands:
                    kmer = min(kmer, revcomp(kmer))
                for g in want.get(kmer, ()):
                    expected[i, g] += 1
        for step in STEPS:
            votes, found = table_class(step).build(genomes, k, both_strands).votes(reads)
            assert np.array_equal(votes, expected), step
            assert found[-2] == 0  # shorter than k


def test_exact_reads_are_assigned_to_the_genomes_that_contain_them():
    rng = random.Random(4)
    genomes = collection(rng, 6, 3000, 0.01)
    reads, truth = [], []
    for _ in range(200):
        g = rng.randrange(len(genomes))
        start = rng.randrange(len(genomes[g]) - 100)
        read = genomes[g][start : start + 100]
        truth.append([i for i, genome in enumerate(genomes) if read in genome])
        reads.append(revcomp(read) if rng.random() < 0.5 else read)
    for step in STEPS:
        assigned, _, found = assign(table_class(step).build(genomes, 21), reads)
        assert all(set(want) <= set(got) for got, want in zip(assigned, truth))  # never misses a true genome
        assert sum(got == want for got, want in zip(assigned, truth)) >= 195
        assert (found == 80).all()


def test_command_line_writes_assignments_and_scores_them():
    rng = random.Random(6)
    genomes = collection(rng, 4, 4000, 0.01)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "c"
        directory.mkdir()
        write_fasta(directory / "genomes.fasta", [(f"g{i:03d}", g) for i, g in enumerate(genomes)])
        reads = sample_reads(genomes, rng, 50, 100, 0.0, True)
        add_truth(reads, genomes)
        (directory / "n004").mkdir()
        write_reads(directory / "n004" / "reads_err0", reads)
        outputs = []
        for step in STEPS:
            out = Path(tmp) / step
            assert assign_main(["--collection", str(directory), "--k", "21", "--step", step, "--out", str(out)]) == 0
            outputs.append((out / "reads_err0.tsv").read_text())
        assert outputs[0] == outputs[1]
        rows = [line.split("\t") for line in outputs[0].splitlines()[1:]]
        truth = read_truth(directory / "n004" / "reads_err0.tsv", 4)
        assigned = [[] if row[-1] == "-" else [int(name[1:]) for name in row[-1].split(",")] for row in rows]
        result = score_reads([row[0] for row in rows], assigned, truth)
        assert result["reads"] == 50 and result["source_found"] == 50
