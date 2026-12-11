"""Tests for the colored de Bruijn graph and its read assignment. Run: python -m pytest"""

import random

import numpy as np
import pytest

from pangenome.debruijn.graph import DebruijnGraph, build_graph, canonical
from pangenome.debruijn.index import DebruijnIndex
from pangenome.debruijn.similarity import similarity_debruijn
from pangenome.data.seq import random_sequence, revcomp


def collection(rng, count=5, length=400, rate=0.03):
    base = random_sequence(rng, length)
    return [base] + ["".join(c if rng.random() > rate else rng.choice("ACGT") for c in base) for _ in range(count - 1)]


def brute_colors(genomes, k, both_strands):
    """Slow reference: {k-mer: genomes that contain it}, from every window of every genome."""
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
def test_graph_holds_every_kmer_with_its_genomes(both_strands):
    rng = random.Random(5)
    for _ in range(25):
        k = rng.choice([1, 2, 3, 5, 8, 21, 31, 32, 45])
        genomes = collection(rng, rng.randint(1, 6), rng.randint(1, 120))
        want = brute_colors(genomes, k, both_strands)
        patterns = {}
        for members in want.values():
            patterns[tuple(sorted(members))] = patterns.get(tuple(sorted(members)), 0) + 1
        table = DebruijnGraph.build(genomes, k, both_strands)
        assert len(table) == len(want)
        assert table.patterns() == patterns
        for kmer, members in list(want.items())[:20]:
            assert table.genomes_with(kmer) == sorted(members)
            if both_strands:
                assert table.genomes_with(revcomp(kmer)) == sorted(members)
        assert table.genomes_with("A" * k if "A" * k not in want else "") in ([], sorted(want.get("A" * k, [])))


def test_forward_graph_example():
    colors, edges = build_graph(["ACGT", "ACGA"], 3, both_strands=False)
    assert colors == {"ACG": {0, 1}, "CGT": {0}, "CGA": {1}}
    assert edges == {"ACG": {"CGT", "CGA"}, "CGT": set(), "CGA": set()}
    # AC and CG overlap, but ACG is in no genome: no edge
    assert build_graph(["AAC", "CG"], 2, both_strands=False)[1]["AC"] == set()


@pytest.mark.parametrize("both_strands", [False, True])
def test_edges_are_the_adjacent_kmers_of_some_genome(both_strands):
    rng = random.Random(8)
    genomes = collection(rng) + ["ACGTNNACGTTGCA", "TTTTTTTTT"]
    for k in (1, 2, 5, 9):
        graph = DebruijnGraph.build(genomes, k, both_strands)
        want = {kmer: set() for kmer in graph.colors}
        for genome in genomes:
            strands = [genome, revcomp(genome)] if both_strands else [genome]
            for strand in strands:
                for i in range(len(strand) - k):
                    edge = strand[i : i + k + 1]
                    if set(edge) <= set("ACGT"):
                        source, target = edge[:k], edge[1:]
                        if both_strands:
                            source, target = canonical(source), canonical(target)
                        want[source].add(target)
                        if both_strands:
                            want[target].add(source)
        assert graph.edges == want, k
        assert set(graph.edges) == set(graph.colors)
        if both_strands:
            assert all(x in graph.edges[y] for x in graph.edges for y in graph.edges[x])  # symmetric
        for kmer, neighbors in want.items():
            assert graph.neighbors(kmer) == sorted(neighbors), (k, kmer)
            if both_strands:
                assert graph.neighbors(revcomp(kmer)) == sorted(neighbors), (k, kmer)


@pytest.mark.parametrize("both_strands", [False, True])
def test_windows_with_other_characters_are_skipped(both_strands):
    genomes = ["ACGTNACGA", "TTNNGACGTAC", "NACG"]
    clean = ["ACGT", "ACGA", "TT", "GACGTAC", "ACG"]  # the same sequences cut at every N
    owner = [0, 0, 1, 1, 2]
    want = {}
    for piece, g in zip(clean, owner):
        for kmer in brute_colors([piece], 3, both_strands):
            want.setdefault(kmer, set()).add(g)
    reads = ["ACGTNACGA", "NNNN", "GACGNTAC"]
    table = DebruijnGraph.build(genomes, 3, both_strands)
    assert len(table) == len(want)
    assert table.genomes_with("GTN") == []
    for kmer, members in want.items():
        assert table.genomes_with(kmer) == sorted(members), kmer
    votes, found = table.votes(reads)
    assert found[1] == 0 and votes[1].sum() == 0  # a read of N only has no k-mer
    cut_at_n = table.votes(["ACGT", "ACGA", "GACG", "TAC"])  # the first and third reads cut at their N
    assert np.array_equal(votes[0], cut_at_n[0][0] + cut_at_n[0][1])
    assert np.array_equal(votes[2], cut_at_n[0][2] + cut_at_n[0][3])


def test_similarity_counts_shared_kmers():
    genomes = collection(random.Random(8), 6, 600)
    for both_strands in (True, False):
        result = similarity_debruijn(genomes, 15, both_strands)
        sets = [set(brute_colors([genome], 15, both_strands)) for genome in genomes]
        for a in range(len(genomes)):
            for b in range(len(genomes)):
                assert result["shared"][a, b] == len(sets[a] & sets[b])
                assert result["union"][a, b] == len(sets[a] | sets[b])
    reversed_too = similarity_debruijn([genomes[0], revcomp(genomes[0])], 15)
    assert reversed_too["similarity"][0, 1] == 1.0  # the same genome, read from the other strand
    assert similarity_debruijn([genomes[0], revcomp(genomes[0])], 15, both_strands=False)["similarity"][0, 1] < 0.1


def test_votes_agree_with_brute_force():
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
        votes, found = DebruijnGraph.build(genomes, k, both_strands).votes(reads)
        assert np.array_equal(votes, expected)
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
    index = DebruijnIndex.build(genomes, k=21)
    assert isinstance(index.table, DebruijnGraph)
    assigned = index.assign(reads)
    _votes, found = index.votes(reads)
    assert all(set(want) <= set(got) for got, want in zip(assigned, truth))  # never misses a true genome
    assert sum(got == want for got, want in zip(assigned, truth)) >= 195
    assert (found == 80).all()
