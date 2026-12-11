"""Tests for data.py, bwt.py and debruijn.py. Run from the repository root:

    python -m pytest flat/tests.py

Everything is checked against a slow brute-force answer on small inputs.
"""

import random
import sys
from operator import itemgetter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so the three files import by plain name

import bwt as bwt_index
import data
import debruijn
from data import random_sequence, revcomp


# ============================================================ brute-force references

def brute_bwt(genomes):
    """Slow reference BWT: sort every suffix of every genome directly. A
    suffix is its remaining bases followed by its genome's terminator;
    terminators sort before bases and in genome order. Returns (BWT as a
    string, document array as a list)."""
    rows = []
    for i, g in enumerate(genomes):
        for p in range(len(g) + 1):
            key = [("ACGT".index(c) + 1, 0) for c in g[p:]] + [(0, i)]
            rows.append((key, g[p - 1] if p > 0 else "$", i))
    rows.sort(key=itemgetter(0))
    return "".join(r[1] for r in rows), [r[2] for r in rows]


def bwt_string(bwt):
    return "".join(bwt_index.SYMBOLS[c] for c in bwt.tolist())


def runs(s):
    return sum(1 for i in range(len(s)) if i == 0 or s[i] != s[i - 1])


def occurrences(pattern, text):
    return sum(text.startswith(pattern, i) for i in range(len(text) - len(pattern) + 1))


def mutated(rng, sequence, rate):
    """The sequence with each base redrawn at random with probability rate."""
    return "".join(c if rng.random() > rate else rng.choice("ACGT") for c in sequence)


def family(seed, length, count=6, rate=0.02):
    """A random genome and count - 1 mutated copies of it."""
    rng = random.Random(seed)
    base = random_sequence(rng, length)
    return [base] + [mutated(rng, base, rate) for _ in range(count - 1)]


def mixed_genomes(rng):
    """One to five short genomes: related, identical, repetitive and unrelated ones."""
    base = random_sequence(rng, rng.randint(1, 40))
    genomes = []
    for _ in range(rng.randint(1, 5)):
        kind = rng.random()
        if kind < 0.3:
            genomes.append(base)
        elif kind < 0.6:
            genomes.append(mutated(rng, base, 0.1))
        elif kind < 0.8:
            genomes.append(rng.choice("ACGT") * rng.randint(1, 30))
        else:
            genomes.append(random_sequence(rng, rng.randint(1, 40)))
    return genomes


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


# ============================================================ bwt.py: building

@pytest.mark.parametrize("both_strands", [False, True])
def test_bwt_and_document_array_match_a_brute_force_suffix_sort(both_strands):
    rng = random.Random(1)
    for _ in range(120):
        genomes = mixed_genomes(rng)
        got_bwt, got_doc = bwt_index.build_bwt(genomes, both_strands)
        sequences = bwt_index.with_reverse_strands(genomes) if both_strands else genomes
        want_bwt, want_doc = brute_bwt(sequences)
        if both_strands:
            want_doc = [s // 2 for s in want_doc]  # two sequences per genome
        assert bwt_string(got_bwt) == want_bwt, genomes
        assert got_doc.tolist() == want_doc, genomes
        assert bwt_index.count_runs(got_bwt) == runs(want_bwt)


def test_bwt_of_duplicates_and_a_one_character_genome():
    for genomes in (["A"], ["ACGACG"], ["ACGT", "ACGT", "ACGT"], ["A", "A", "C"], ["G", "ACGTACGT", "G"]):
        for both_strands in (False, True):
            got_bwt, got_doc = bwt_index.build_bwt(genomes, both_strands)
            sequences = bwt_index.with_reverse_strands(genomes) if both_strands else genomes
            want_bwt, want_doc = brute_bwt(sequences)
            assert bwt_string(got_bwt) == want_bwt
            assert got_doc.tolist() == [s // 2 if both_strands else s for s in want_doc]
            assert int((got_bwt == 0).sum()) == len(sequences)  # one terminator per sequence


def test_sais_recursion_on_a_longer_repetitive_collection():
    # long and repetitive enough that SA-IS has to recurse
    rng = random.Random(4)
    genomes = family(6, 1500, 4) + ["ACGT" * 200, "A" * 300, random_sequence(rng, 1000)]
    got_bwt, got_doc = bwt_index.build_bwt(genomes, both_strands=False)
    # chr(i) is a terminator of its own for genome i and sorts before the bases, in genome order
    text = "".join(g + chr(i) for i, g in enumerate(genomes))
    owner = [i for i, g in enumerate(genomes) for _ in range(len(g) + 1)]

    def suffix_at(p):
        return text[p:]

    order = sorted(range(len(text)), key=suffix_at)
    assert got_doc.tolist() == [owner[p] for p in order]
    assert bwt_string(got_bwt) == "".join(text[p - 1] if text[p - 1] in "ACGT" else "$" for p in order)
    with pytest.raises(ValueError):
        bwt_index.build_bwt(["ACGN"])


# ============================================================ bwt.py: rank, search, votes

def test_run_length_rank_equals_counting():
    rng = random.Random(7)
    for n in (1, 31, 32, 33, 255, 256, 257, 800):  # around the run and block sizes
        for genomes in ([random_sequence(rng, n)], ["A" * n], ["AC" * n, "AC" * n]):
            index = bwt_index.build_index(genomes, both_strands=False)
            plain = bwt_index.plain_bwt(index)
            rows = len(plain)
            assert np.array_equal(plain, bwt_index.build_bwt(genomes, False)[0])
            assert index.first.tolist() == [0] + np.cumsum(np.bincount(plain, minlength=5)).tolist()
            for i in sorted({0, 1, rows // 3, 255, 256, 257, rows - 1, rows} & set(range(rows + 1))):
                for c in range(5):
                    assert bwt_index.rank(index, c, i) == int((plain[:i] == c).sum()), (n, c, i)


@pytest.mark.parametrize("both_strands", [True, False])
def test_search_counts_and_genomes_match_brute_force(both_strands):
    genomes = family(11, 3000)
    genomes.append(genomes[2])  # an exact duplicate
    index = bwt_index.build_index(genomes, both_strands)
    texts = [[g, revcomp(g)] if both_strands else [g] for g in genomes]
    rng = random.Random(2)
    patterns = [random_sequence(rng, length) for length in (8, 15, 30)]
    for _ in range(120):
        g = rng.choice(genomes)
        length = rng.choice([1, 2, 5, 12, 40, 150])
        start = rng.randrange(len(g) - length)
        patterns += [g[start:start + length], revcomp(g[start:start + length])]
    for p in patterns:
        lo, hi = bwt_index.search(index, p)
        assert hi - lo == sum(occurrences(p, t) for strands in texts for t in strands), p
        assert bwt_index.count(index, p) == hi - lo
        assert bwt_index.genomes_with(index, p) == [i for i, strands in enumerate(texts) if any(p in t for t in strands)], p


def test_no_match_across_sequences_or_with_other_characters():
    genomes = family(11, 3000)
    index = bwt_index.build_index(genomes)
    a = genomes[0]
    junction = a[-10:] + revcomp(a)[:10]  # end of one sequence followed by the start of the next
    assert all(junction not in t for g in genomes for t in (g, revcomp(g)))
    assert bwt_index.count(index, junction) == 0
    assert bwt_index.search(index, a[:10] + "N" + a[11:20]) == (0, 0)
    assert bwt_index.count(index, "") == len(bwt_index.plain_bwt(index))


def brute_votes(read, genomes, min_length):
    """The voting of bwt.votes done with string searches: (votes per genome, matched bases)."""
    texts = [(g, revcomp(g)) for g in genomes]
    votes = [0] * len(genomes)
    matched = 0
    end = len(read)
    while end > 0:
        begin = end
        while begin > 0 and read[begin - 1] in "ACGT" and any(read[begin - 1:end] in t for pair in texts for t in pair):
            begin -= 1
        if end - begin >= min_length:
            matched += end - begin
            for g, pair in enumerate(texts):
                if any(read[begin:end] in t for t in pair):
                    votes[g] += end - begin
        end = begin - 1
    return votes, matched


def test_votes_match_brute_force():
    genomes = family(12, 1500, 5) + [random_sequence(random.Random(13), 1500)]
    index = bwt_index.build_index(genomes)
    rng = random.Random(4)
    reads = []
    for _ in range(60):
        g = rng.choice(genomes)
        start = rng.randrange(len(g) - 80)
        read = mutated(rng, g[start:start + 80], 0.03)
        reads.append(revcomp(read) if rng.random() < 0.5 else read)
    reads += ["ACGTNNACGT", "", random_sequence(rng, 80), genomes[0][:40] + "N" + genomes[0][41:90]]
    for min_length in (12, 20):
        votes, matched = bwt_index.votes(index, reads, min_length)
        assert votes.shape == (len(reads), len(genomes)) and matched.shape == (len(reads),)
        for i, read in enumerate(reads):
            want_votes, want_matched = brute_votes(read, genomes, min_length)
            assert votes[i].tolist() == want_votes, read
            assert matched[i] == want_matched, read
    assert bwt_index.votes(index, [])[0].shape == (0, len(genomes))


def test_error_free_reads_are_assigned_to_exactly_the_genomes_that_contain_them():
    genomes = family(8, 20_000)
    index = bwt_index.build_index(genomes)
    rng = random.Random(8)
    reads = []
    for _ in range(200):
        g = rng.choice(genomes)
        start = rng.randrange(len(g) - 150)
        reads.append(g[start:start + 150])
    reads += [revcomp(r) for r in reads[:50]]
    assigned = bwt_index.assign(index, reads)
    for read, got in zip(reads, assigned):
        assert got == [i for i, g in enumerate(genomes) if read in g or revcomp(read) in g]
    junk = random_sequence(random.Random(99), 150)
    assert bwt_index.assign(index, [junk, "ACGT", ""]) == [[], [], []]
    # a forward-only index misses a read from the minus strand
    read = revcomp(genomes[0][300:450])
    assert 0 in bwt_index.assign(index, [read])[0]
    assert bwt_index.assign(bwt_index.build_index(genomes, both_strands=False), [read]) == [[]]


def test_save_and_load_round_trip(tmp_path):
    genomes = family(3, 2000, 4)
    reads = [g[100:220] for g in genomes] + [revcomp(genomes[1][500:640])]
    for both_strands in (True, False):
        index = bwt_index.build_index(genomes, both_strands)
        path = bwt_index.save_index(index, tmp_path / f"index_{both_strands}")
        assert path.suffix == ".npz"
        loaded = bwt_index.load_index(path)
        assert (loaded.num_genomes, loaded.both_strands) == (4, both_strands)
        for name in ("runs", "start", "occ", "doc", "first"):
            assert np.array_equal(getattr(loaded, name), getattr(index, name)), name
            assert getattr(loaded, name).dtype == getattr(index, name).dtype, name
        assert bwt_index.index_bytes(loaded) == bwt_index.index_bytes(index)
        assert bwt_index.assign(loaded, reads) == bwt_index.assign(index, reads)
        assert np.array_equal(bwt_index.distances(loaded), bwt_index.distances(index))


# ============================================================ bwt.py: similarity

def test_pairwise_runs_equal_the_runs_of_each_pairs_own_bwt():
    rng = random.Random(2)
    base = random_sequence(rng, 60)
    genomes = [base, base, base[:30] + random_sequence(rng, 30), random_sequence(rng, 50), "A" * 20,
               mutated(rng, base, 0.05)]
    for both_strands in (False, True):
        bwt, doc = bwt_index.build_bwt(genomes, both_strands)
        got = bwt_index.pairwise_runs(bwt, doc, len(genomes))
        for a in range(len(genomes)):
            for b in range(a, len(genomes)):
                pair = [genomes[a]] if a == b else [genomes[a], genomes[b]]
                if both_strands:
                    pair = bwt_index.with_reverse_strands(pair)
                assert got[a, b] == got[b, a] == runs(brute_bwt(pair)[0]), (a, b)


def test_distance_is_0_for_identical_and_1_for_unrelated_genomes():
    rng = random.Random(3)
    a, b = random_sequence(rng, 20_000), random_sequence(rng, 20_000)
    close = mutated(random.Random(4), a, 0.01)
    distance = bwt_index.distances(bwt_index.build_index([a, a, b, close]))
    assert distance[0, 1] < 0.001   # identical
    assert distance[0, 2] > 0.95    # unrelated
    assert distance[0, 1] < distance[0, 3] < distance[0, 2]
    assert np.allclose(distance, distance.T) and not np.diag(distance).any()
    bwt, doc = bwt_index.build_bwt([a, a, b, close])
    assert np.array_equal(distance, bwt_index.run_distance(bwt_index.pairwise_runs(bwt, doc, 4)))


def test_reverse_complemented_genome_comes_out_similar():
    a = random_sequence(random.Random(5), 20_000)
    b = mutated(random.Random(6), a, 0.02)
    inverted = a[:5_000] + revcomp(a[5_000:15_000]) + a[15_000:]
    genomes = [a, b, revcomp(b), inverted]
    both = bwt_index.distances(bwt_index.build_index(genomes))
    assert abs(both[0, 1] - both[0, 2]) < 1e-3  # the strand of b does not matter
    assert abs(both[1, 2]) < 1e-3               # b and its reverse complement are the same genome
    assert both[0, 3] < 0.01                    # an inverted segment
    forward = bwt_index.distances(bwt_index.build_index(genomes, both_strands=False))
    assert forward[0, 2] > 0.9                  # forward strand only: the reverse complement looks unrelated
    assert forward[0, 3] > 0.25


# ============================================================ debruijn.py

def test_canonical_and_the_forward_graph_example():
    assert debruijn.canonical("ACG") == debruijn.canonical("CGT") == "ACG"
    assert debruijn.canonical("ACGT") == "ACGT"  # its own reverse complement
    graph = debruijn.build_graph(["ACGT", "ACGA"], 3, both_strands=False)
    assert graph.colors == {"ACG": {0, 1}, "CGT": {0}, "CGA": {1}}
    assert graph.edges == {"ACG": {"CGT", "CGA"}, "CGT": set(), "CGA": set()}
    assert (graph.k, graph.num_genomes, graph.both_strands) == (3, 2, False)
    # AC and CG overlap, but ACG is in no genome: no edge
    assert debruijn.build_graph(["AAC", "CG"], 2, both_strands=False).edges["AC"] == set()
    with pytest.raises(ValueError):
        debruijn.build_graph(["ACGT"], 0)


@pytest.mark.parametrize("both_strands", [True, False])
def test_graph_holds_every_kmer_with_its_genomes(both_strands):
    rng = random.Random(5)
    for _ in range(25):
        k = rng.choice([1, 2, 3, 5, 8, 21, 31, 32, 45])
        genomes = family(rng.random(), rng.randint(1, 120), rng.randint(1, 6), 0.03)
        want = brute_colors(genomes, k, both_strands)
        graph = debruijn.build_graph(genomes, k, both_strands)
        assert graph.colors == want
        for kmer, members in list(want.items())[:20]:
            assert debruijn.genomes_with(graph, kmer) == sorted(members)
            if both_strands:
                assert debruijn.genomes_with(graph, revcomp(kmer)) == sorted(members)
        if "A" * k not in want:
            assert debruijn.genomes_with(graph, "A" * k) == []


@pytest.mark.parametrize("both_strands", [False, True])
def test_edges_are_the_adjacent_kmers_of_some_genome(both_strands):
    genomes = family(8, 400, 5, 0.03) + ["ACGTNNACGTTGCA", "TTTTTTTTT"]
    for k in (1, 2, 5, 9):
        graph = debruijn.build_graph(genomes, k, both_strands)
        want = {kmer: set() for kmer in graph.colors}
        for genome in genomes:
            for strand in ([genome, revcomp(genome)] if both_strands else [genome]):
                for i in range(len(strand) - k):
                    edge = strand[i : i + k + 1]
                    if set(edge) <= set("ACGT"):
                        source, target = edge[:k], edge[1:]
                        if both_strands:
                            source, target = debruijn.canonical(source), debruijn.canonical(target)
                            want[target].add(source)
                        want[source].add(target)
        assert graph.edges == want, k
        if both_strands:
            assert all(x in graph.edges[y] for x in graph.edges for y in graph.edges[x])  # symmetric
        for kmer, joined in list(want.items())[:50]:
            assert debruijn.neighbors(graph, kmer) == sorted(joined), (k, kmer)
            if both_strands:
                assert debruijn.neighbors(graph, revcomp(kmer)) == sorted(joined), (k, kmer)


@pytest.mark.parametrize("both_strands", [False, True])
def test_windows_with_other_characters_are_skipped(both_strands):
    genomes = ["ACGTNACGA", "TTNNGACGTAC", "NACG"]
    pieces = ["ACGT", "ACGA", "TT", "GACGTAC", "ACG"]  # the same sequences cut at every N
    owner = [0, 0, 1, 1, 2]
    want = {}
    for piece, g in zip(pieces, owner):
        for kmer in brute_colors([piece], 3, both_strands):
            want.setdefault(kmer, set()).add(g)
    graph = debruijn.build_graph(genomes, 3, both_strands)
    assert graph.colors == want
    assert debruijn.genomes_with(graph, "GTN") == []
    votes, found = debruijn.votes(graph, ["ACGTNACGA", "NNNN", "GACGNTAC"])
    assert found[1] == 0 and votes[1].sum() == 0  # a read of N only has no k-mer
    cut = debruijn.votes(graph, ["ACGT", "ACGA", "GACG", "TAC"])[0]  # the first and third reads cut at their N
    assert np.array_equal(votes[0], cut[0] + cut[1])
    assert np.array_equal(votes[2], cut[2] + cut[3])


def test_graph_votes_and_assignment_match_brute_force():
    rng = random.Random(11)
    genomes = family(11, 500, 5, 0.03)
    k = 11
    reads = []
    for _ in range(60):
        g = rng.choice(genomes)
        start = rng.randrange(len(g) - 60)
        read = g[start : start + rng.randint(5, 60)]
        if rng.random() < 0.5:
            read = revcomp(read)
        if rng.random() < 0.4 and len(read) > 20:
            read = read[:10] + rng.choice("ACGT") + read[11:]
        reads.append(read)
    reads += [random_sequence(rng, 40), "ACG", "ACGTN" * 8]
    for both_strands in (True, False):
        colors = brute_colors(genomes, k, both_strands)
        want = np.zeros((len(reads), len(genomes)), dtype=np.int64)
        want_found = np.zeros(len(reads), dtype=np.int64)
        for i, read in enumerate(reads):
            for j in range(len(read) - k + 1):
                kmer = read[j : j + k]
                if both_strands:
                    kmer = min(kmer, revcomp(kmer))
                want_found[i] += kmer in colors
                for g in colors.get(kmer, ()):
                    want[i, g] += 1
        graph = debruijn.build_graph(genomes, k, both_strands)
        votes, found = debruijn.votes(graph, reads)
        assert np.array_equal(votes, want)
        assert np.array_equal(found, want_found)
        assert debruijn.assign(graph, reads) == data.top_voted(want)
        assert debruijn.assign(graph, reads)[-2:] == [[], []]  # shorter than k, and no full window without N


def test_graph_similarity_counts_shared_kmers():
    genomes = family(8, 600, 6, 0.03)
    for both_strands in (True, False):
        graph = debruijn.build_graph(genomes, 15, both_strands)
        shared = debruijn.shared_kmers(graph)
        union = debruijn.union_kmers(shared)
        distance = debruijn.distances(graph)
        sets = [set(brute_colors([genome], 15, both_strands)) for genome in genomes]
        for a in range(len(genomes)):
            for b in range(len(genomes)):
                assert shared[a, b] == len(sets[a] & sets[b])
                assert union[a, b] == len(sets[a] | sets[b])
                assert distance[a, b] == 1 - len(sets[a] & sets[b]) / len(sets[a] | sets[b])
    pair = [genomes[0], revcomp(genomes[0])]
    assert debruijn.distances(debruijn.build_graph(pair, 15))[0, 1] == 0.0  # the same genome on the other strand
    assert debruijn.distances(debruijn.build_graph(pair, 15, both_strands=False))[0, 1] > 0.9


def test_both_indexes_agree_on_error_free_reads():
    genomes = family(3, 3000, 4, 0.02) + [random_sequence(random.Random(9), 3000)]
    reads = data.sample_read_set(genomes, random.Random(5), 60, 100, 0.0)
    want = [true_set for _source, true_set in reads.truth.values()]
    assert bwt_index.assign(bwt_index.build_index(genomes), reads.sequences) == want
    by_graph = debruijn.assign(debruijn.build_graph(genomes, 21), reads.sequences)
    assert all(set(w) <= set(got) for got, w in zip(by_graph, want))  # the graph never misses a true genome
    assert sum(got == w for got, w in zip(by_graph, want)) >= 58


# ============================================================ data.py

def test_fasta_round_trip_and_small_sequence_helpers(tmp_path):
    records = [("g0 first", "ACGT" * 50), ("g1", "A"), ("g2", "")]
    for width in (80, 0):
        data.write_fasta(tmp_path / "x.fasta", records, width)
        assert data.read_fasta(tmp_path / "x.fasta") == records
    assert revcomp("AACGN") == "NCGTT"
    assert data.clean("acgNNt-") == ("ACGT", 3)
    assert data.codes("ACGTN").tolist() == [0, 1, 2, 3, 4]
    assert data.symbols("ACGTN").tolist() == [1, 2, 3, 4, 0]
    assert data.packed_kmers("ACGT", 2).tolist() == [0b0001, 0b0110, 0b1011]
    assert data.rng_for(1, "a").random() == data.rng_for(1, "a").random() != data.rng_for(1, "b").random()
    assert data.random_genomes(50, 3, 7) == data.random_genomes(50, 3, 7)


def test_read_truth_is_right_on_either_strand():
    genomes = family(21, 4000, 5, 0.01)
    genomes.append(revcomp(genomes[0]))  # holds every read of genome 0 on its other strand
    for error_rate in (0.0, 0.05):
        reads = data.sample_read_set(genomes, random.Random(3), 150, 100, error_rate)
        again = data.sample_read_set(genomes, random.Random(3), 150, 100, error_rate)
        assert (reads.ids, reads.sequences, reads.truth) == (again.ids, again.sequences, again.truth)
        assert reads.ids[:2] == ["r000000", "r000001"] and len(reads.sequences) == 150
        _reads, sources, windows = data.cut_reads(genomes, random.Random(3), 150, 100, error_rate)
        differing = 0
        for read_id, read, source, window in zip(reads.ids, reads.sequences, sources, windows):
            want = [i for i, g in enumerate(genomes) if window in g or revcomp(window) in g]
            assert reads.truth[read_id] == (source, want)
            assert source in want and len(read) == 100
            differing += read not in (window, revcomp(window))
        assert (differing == 0) == (error_rate == 0.0)
        assert any({0, 5} <= set(true_set) for _source, true_set in reads.truth.values())
    assert data.exact_presence(["ACG", "TTT", "CGT"], ["AACGA", "TTTT", "GGG"]) == [[0], [1], []]


def test_top_voted():
    votes = np.array([[3, 3, 0], [0, 0, 0], [1, 5, 2], [0, 0, 7]])
    assert data.top_voted(votes) == [[0, 1], [], [1], [2]]
    assert data.top_voted(np.zeros((0, 3), dtype=np.int64)) == []


def test_score_reads_spearman_and_agreement():
    truth = {"a": (0, [0, 1]), "b": (2, [2]), "c": (1, [1])}
    got = data.score_reads(["a", "b", "c", "not in truth"], [[0, 1], [2, 3], [], [5]], truth)
    assert (got["reads"], got["assigned"], got["exact_set"], got["source_found"]) == (3, 2, 1, 2)
    assert got["precision"] == pytest.approx(0.75)
    assert got["recall"] == pytest.approx(2 / 3)
    assert data.spearman(np.array([1.0, 2, 3, 4]), np.array([10.0, 20, 30, 45])) == pytest.approx(1.0)
    assert data.spearman(np.array([1.0, 2, 3, 4]), np.array([4.0, 3, 2, 1])) == pytest.approx(-1.0)
    reference = np.array([[0, 1, 4.0], [1, 0, 2], [4, 2, 0]])
    assert data.agreement(reference * 3, reference) == (pytest.approx(1.0), 3)
    wrong = np.array([[0, 3, 4.0], [3, 0, 2], [4, 2, 0]])  # genome 1 now looks nearest to genome 2, not 0
    correlation, nearest = data.agreement(wrong, reference)
    assert correlation < 1 and nearest == 2
    assert data.agreement(np.ones((3, 3)), reference)[0] == 0.0  # nothing to rank


ALIGNMENTS = {  # locus -> rows of species 1, 2, 3
    1: ["ACGTACGT", "ACGTACGA", "AC--ACGT"],
    2: ["AAAA-", "AAAAT", "CAAA-"],
}


def write_alf_run(run):
    """Write the DB/ and MSA/ folders of an ALF run by hand, one species per alignment row."""
    (run / "DB").mkdir(parents=True)
    (run / "MSA").mkdir()
    for s in range(3):
        records = [(f"G{locus}_SE{s + 1:03d}, sequence type: dna, locus: {locus}", rows[s].replace("-", ""))
                   for locus, rows in sorted(ALIGNMENTS.items())]
        data.write_fasta(run / "DB" / f"SE{s + 1:03d}_dna.fa", records, width=0)
        data.write_fasta(run / "DB" / f"SE{s + 1:03d}_aa.fa", [("ignored", "AAA")])
    for locus, rows in ALIGNMENTS.items():
        data.write_fasta(run / "MSA" / f"MSA_{locus}_dna.fa",
                         [(f"S{s + 1:03d}/{locus:05d}", row) for s, row in enumerate(rows)], width=0)


def test_loading_an_alf_run_and_a_fasta_collection(tmp_path):
    run = tmp_path / "d0.01" / "alf"
    write_alf_run(run)
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    assert data.find_run(tmp_path / "d0.01") == data.find_run(run) == run
    assert data.find_run(tmp_path) is None
    for folder in (tmp_path / "d0.01", run):  # the run itself or the folder around it
        assert data.load_collection(folder) == ["ACGTACGTAAAA", "ACGTACGAAAAAT", "ACACGTCAAA"]
        assert data.load_collection(folder, 2) == ["ACGTACGTAAAA", "ACGTACGAAAAAT"]
        with pytest.raises(ValueError):
            data.load_collection(folder, 4)
    with pytest.raises(FileNotFoundError):
        data.load_collection(tmp_path)

    plain = tmp_path / "plain"
    plain.mkdir()
    data.write_fasta(plain / "genomes.fasta", [("a", "ACGT"), ("b", "GGCC")])
    assert data.load_collection(plain) == ["ACGT", "GGCC"]
    assert data.load_collection(plain, 1) == ["ACGT"]
    assert data.true_distances(plain) is None  # only an ALF run has a ground truth
    assert {p: p.read_bytes() for p in run.rglob("*") if p.is_file()} == before  # ALF's files are left alone


def test_true_distances_of_an_alf_run(tmp_path):
    write_alf_run(tmp_path / "alf")
    got = data.true_distances(tmp_path)
    assert got.shape == (3, 3)
    # pair (1, 2): one mismatch in locus 1, one base against a gap in locus 2, 13 columns
    assert got[0, 1] == pytest.approx(2 / 13)
    # pair (1, 3): two gap columns in locus 1, one mismatch in locus 2; the last column of
    # locus 2 is a gap in both and is not compared
    assert got[0, 2] == pytest.approx(3 / 12)
    assert np.array_equal(got, got.T) and not np.diag(got).any()
    assert np.array_equal(data.true_distances(tmp_path / "alf", 2), got[:2, :2])


def test_tables_and_timing(tmp_path):
    rows = [{"method": "bwt", "genomes": 4, "seconds": 0.5}, {"method": "debruijn", "genomes": 4, "seconds": 1.25}]
    path = tmp_path / "new_folder" / "table.tsv"
    assert data.saved_rows(path) == []
    data.write_table(path, rows)
    assert data.read_table(path).to_dict("records") == rows
    assert data.saved_rows(path)[1] == {"method": "debruijn", "genomes": "4", "seconds": "1.25"}
    seconds, peak = data.time_and_memory(bytearray, 1_000_000)
    assert seconds >= 0 and peak >= 1_000_000
    assert data.peak_memory() > 1_000_000
