"""Tests for both-strand indexing, backward search, and read assignment.
Run: python -m pytest"""

import random
import unittest

import numpy as np

from pangenome.scoring import score_reads as score
from pangenome.bwt.fm_index import BwtIndex, PlainBwtIndex
from pangenome.bwt.stores import STEP
from pangenome.bwt.text import count_runs, with_reverse_strands
from shared import build_bwt
from pangenome.bwt.construction import bwt_prefix_doubling, bwt_sais
from tree_genomes import simulate_tree_collection
from pangenome.data.seq import random_sequence, revcomp


def build_index(genomes, both_strands=True):
    """The baseline index."""
    return PlainBwtIndex.build(genomes, both_strands)


def occurrences(pattern: str, text: str) -> int:
    return sum(text.startswith(pattern, i) for i in range(len(text) - len(pattern) + 1))


def tree_genomes(length=6000, copies=6, divergence=0.03, seed=11):
    ref = random_sequence(random.Random(seed), length)
    return simulate_tree_collection(ref, copies, divergence, seed=seed, height=3, variation=0.8)[0]


class BothStrandsTests(unittest.TestCase):
    def test_both_strand_bwt_is_the_bwt_of_genomes_and_reverse_complements(self):
        genomes = tree_genomes(600, 4)
        want_bwt, want_seq = build_bwt(with_reverse_strands(genomes))
        for builder in (bwt_prefix_doubling, bwt_sais):
            bwt, doc = build_bwt(genomes, True, builder)
            self.assertTrue(np.array_equal(bwt, want_bwt))
            self.assertTrue(np.array_equal(doc, want_seq // 2))
        self.assertEqual(int((bwt == 0).sum()), 8)  # one terminator per sequence

    def test_strand_no_longer_matters(self):
        a, b, _, _ = tree_genomes(20_000, 4, 0.02)
        res = BwtIndex.similarity_sweep([a, b, revcomp(b)])
        # the same four sequences in a different order. Ties between suffixes that run to a
        # terminator are broken differently, which can move a run or two
        self.assertAlmostEqual(res["distance"][0, 1], res["distance"][0, 2], places=3)
        self.assertLessEqual(abs(int(res["runs"][0, 1]) - int(res["runs"][0, 2])), 4)
        self.assertLess(abs(res["distance"][1, 2]), 1e-3)
        forward = BwtIndex.similarity_sweep([a, b, revcomp(b)], both_strands=False)
        self.assertGreater(forward["distance"][0, 2], 0.9)  # forward strand only: the reverse complement looks unrelated

    def test_inverted_segment_stays_similar(self):
        a = random_sequence(random.Random(5), 30_000)
        inverted = a[:10_000] + revcomp(a[10_000:20_000]) + a[20_000:]
        self.assertLess(BwtIndex.similarity_sweep([a, inverted])["distance"][0, 1], 0.01)
        self.assertGreater(BwtIndex.similarity_sweep([a, inverted], both_strands=False)["distance"][0, 1], 0.25)

    def test_every_version_agrees_on_both_strands(self):
        genomes = tree_genomes(3000, 5)
        want = BwtIndex.similarity_sweep(genomes)["runs"]
        self.assertEqual(want[0, 0], count_runs(build_bwt([genomes[0], revcomp(genomes[0])])[0]))
        for got in (BwtIndex.similarity_sweep(genomes, builder=bwt_sais), BwtIndex.similarity_naive(genomes), BwtIndex.similarity_sweep(genomes, workers=2),
                    BwtIndex.similarity_naive(genomes, workers=2)):
            self.assertTrue(np.array_equal(got["runs"], want))


class BackwardSearchTests(unittest.TestCase):
    def setUp(self):
        self.genomes = tree_genomes()
        self.index = build_index(self.genomes)
        self.rng = random.Random(2)

    def patterns(self):
        for _ in range(150):
            g = self.rng.choice(self.genomes)
            length = self.rng.choice([1, 2, 5, 12, 40, 150])
            start = self.rng.randrange(len(g) - length)
            yield g[start:start + length]
            yield revcomp(g[start:start + length])
        for length in (8, 15, 30):
            yield random_sequence(self.rng, length)

    def test_counts_and_genomes_match_brute_force(self):
        for both in (True, False):
            index = build_index(self.genomes, both)
            texts = [[g, revcomp(g)] if both else [g] for g in self.genomes]
            for p in self.patterns():
                count = sum(occurrences(p, t) for strands in texts for t in strands)
                self.assertEqual(index.count(p), count, p)
                want = [i for i, strands in enumerate(texts) if any(p in t for t in strands)]
                self.assertEqual(index.genomes_with(p), want, p)

    def test_no_match_across_sequences_or_with_other_characters(self):
        a, b = self.genomes[0], self.genomes[1]
        junction = a[-10:] + revcomp(a)[:10]  # end of one sequence followed by the start of the next
        if all(junction not in t for g in self.genomes for t in (g, revcomp(g))):
            self.assertEqual(self.index.count(junction), 0)
        self.assertEqual(self.index.count(a[:10] + "N" + a[11:20]), 0)
        self.assertEqual(self.index.count(""), len(self.index.bwt))
        self.assertEqual(self.index.genomes_with(b[100:400]), [i for i, g in enumerate(self.genomes) if b[100:400] in g])

    def test_rank_table_at_block_edges(self):
        for n in (1, STEP - 1, STEP, STEP + 1, 3 * STEP):
            text = random_sequence(self.rng, n)
            index = build_index([text], both_strands=False)
            for length in (1, 2, 3):
                for start in range(0, max(n - length, 1), 7):
                    p = text[start:start + length]
                    self.assertEqual(index.count(p), occurrences(p, text), (n, p))


class AssignmentTests(unittest.TestCase):
    def setUp(self):
        self.genomes = tree_genomes(20_000, 6, 0.02)
        self.index = build_index(self.genomes)
        self.rng = random.Random(8)

    def window(self, length=150):
        g = self.rng.randrange(len(self.genomes))
        start = self.rng.randrange(len(self.genomes[g]) - length)
        return g, self.genomes[g][start:start + length]

    def test_error_free_reads_get_exactly_the_genomes_that_contain_them(self):
        reads = [self.window()[1] for _ in range(200)]
        reads += [revcomp(r) for r in reads[:50]]
        for read, got in zip(reads, self.index.assign(reads)):
            want = [i for i, g in enumerate(self.genomes) if read in g or revcomp(read) in g]
            self.assertEqual(got, want)

    def test_reads_with_errors_still_find_their_source(self):
        hits = same = 0
        reads, sources, truths = [], [], []
        for _ in range(300):
            g, read = self.window()
            truths.append([i for i, x in enumerate(self.genomes) if read in x])
            chars = list(read)
            for p in self.rng.sample(range(len(read)), 2):
                chars[p] = self.rng.choice([c for c in "ACGT" if c != chars[p]])
            reads.append("".join(chars))
            sources.append(g)
        for got, source, want in zip(self.index.assign(reads), sources, truths):
            hits += source in got
            same += got == want
        self.assertGreater(hits, 290)
        self.assertGreater(same, 240)

    def test_unrelated_and_short_reads_are_unassigned(self):
        junk = random_sequence(random.Random(99), 150)
        self.assertEqual(self.index.assign([junk, "ACGT", ""]), [[], [], []])
        votes, matched = self.index.votes([self.genomes[0][:100]], min_length=20)
        self.assertEqual(matched.tolist(), [100])
        self.assertEqual(votes[0, 0], 100)

    def test_score(self):
        truth = {"a": (0, [0, 1]), "b": (2, [2]), "c": (1, [1])}
        got = score(["a", "b", "c"], [[0, 1], [2, 3], []], truth)
        self.assertEqual((got["reads"], got["assigned"], got["exact_set"], got["source_found"]), (3, 2, 1, 2))
        self.assertAlmostEqual(got["precision"], 0.75)
        self.assertAlmostEqual(got["recall"], 2 / 3)




if __name__ == "__main__":
    unittest.main()
