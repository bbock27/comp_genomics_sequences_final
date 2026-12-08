"""Every builder in pangenome.bwt.construction gives the same BWT and document array."""

import random
import unittest

import numpy as np

from pangenome.bwt.construction import BUILDERS, build_bwt, builder
from pangenome.bwt.construction.dc3 import build_bwt_dc3
from pangenome.bwt.construction.insertion import build_bwt_insertion
from pangenome.bwt.construction.pfp import STATS, build_bwt_pfp
from pangenome.bwt.construction.merge import PASSES, build_bwt_merge, merge_bwts


def collection(seed: int, count: int, length: int) -> list[str]:
    rng = random.Random(seed)
    root = [rng.choice("ACGT") for _ in range(length)]
    genomes = []
    for _ in range(count):
        copy = list(root)
        for _ in range(max(1, length // 50)):
            copy[rng.randrange(length)] = rng.choice("ACGT")
        genomes.append("".join(copy[: length - rng.randrange(1 + length // 20)]))
    return genomes


CASES = [
    ["A"],
    ["ACGT", "ACGT"],
    ["AAAAAAAAAAAAAAAAAAAAAAAAA", "AAAAAAAAAAAAAAAAAAAAAAAAA", "AAAA"],
    ["ACGTACGTACGTACGTACGTACGTACGT", "CGTACGTACGTACGTACG", "T"],
    collection(1, 5, 700),
    collection(2, 7, 300) + ["ACGT" * 60],
    collection(3, 3, 2500) * 2,   # exact duplicates
]


class TestConstruction(unittest.TestCase):
    def test_all_builders_agree(self):
        for case, genomes in enumerate(CASES):
            for both in (False, True):
                expected_bwt, expected_doc = build_bwt(genomes, both)
                for name, build in BUILDERS.items():
                    bwt, doc = build(genomes, both)
                    self.assertTrue(np.array_equal(bwt, expected_bwt), (name, case, both))
                    self.assertTrue(np.array_equal(doc, expected_doc), (name, case, both))

    def test_pfp_windows(self):
        for w, p in ((1, 1), (2, 3), (4, 5), (6, 20), (10, 100)):
            for case, genomes in enumerate(CASES):
                for both in (False, True):
                    expected_bwt, expected_doc = build_bwt(genomes, both)
                    bwt, doc = build_bwt_pfp(genomes, both, w, p)
                    self.assertTrue(np.array_equal(bwt, expected_bwt), (w, p, case, both))
                    self.assertTrue(np.array_equal(doc, expected_doc), (w, p, case, both))
        build_bwt_pfp(collection(8, 6, 4000), True, 4, 10)
        self.assertEqual(STATS["text"], 2 * sum(len(g) + 1 for g in collection(8, 6, 4000)))
        self.assertLess(STATS["dictionary"], STATS["text"])

    def test_insertion_with_small_blocks(self):
        # blocks and groups small enough that both split many times
        for block, fanout in ((4, 4), (8, 4), (5, 7), (64, 8)):
            for case, genomes in enumerate(CASES):
                for both in (False, True):
                    expected_bwt, expected_doc = build_bwt(genomes, both)
                    bwt, doc = build_bwt_insertion(genomes, both, block, fanout)
                    self.assertTrue(np.array_equal(bwt, expected_bwt), (block, fanout, case, both))
                    self.assertTrue(np.array_equal(doc, expected_doc), (block, fanout, case, both))

    def test_dc3_lengths(self):
        rng = random.Random(6)
        for length in range(1, 40):  # every remainder mod 3, and the smallest texts
            genomes = ["".join(rng.choice("AC") for _ in range(length)), "".join(rng.choice("ACGT") for _ in range(3))]
            expected_bwt, expected_doc = build_bwt(genomes, True)
            bwt, doc = build_bwt_dc3(genomes, True)
            self.assertTrue(np.array_equal(bwt, expected_bwt), length)
            self.assertTrue(np.array_equal(doc, expected_doc), length)

    def test_unknown_builder(self):
        with self.assertRaises(ValueError):
            builder("nope")

    def test_merge_two_collections(self):
        genomes = collection(4, 6, 400)
        bwt_a, doc_a = build_bwt(genomes[:4])
        bwt_b, doc_b = build_bwt(genomes[4:])
        bwt, doc, passes = merge_bwts(bwt_a, doc_a, bwt_b, doc_b + 4)
        expected_bwt, expected_doc = build_bwt(genomes)
        self.assertTrue(np.array_equal(bwt, expected_bwt))
        self.assertTrue(np.array_equal(doc, expected_doc))
        self.assertGreater(passes, 1)
        with self.assertRaises(RuntimeError):
            merge_bwts(bwt_a, doc_a, bwt_b, doc_b + 4, max_passes=2)

    def test_merge_passes_follow_shared_length(self):
        rng = random.Random(5)
        a = "".join(rng.choice("ACGT") for _ in range(3000))
        b = "".join(rng.choice("ACGT") for _ in range(3000))
        build_bwt_merge([a, b])
        unrelated = PASSES[-1][1]
        build_bwt_merge([a, a])
        identical = PASSES[-1][1]
        # the same genome with a smaller last base: every suffix of the copy
        # belongs before its twin, which shows only at the very end
        build_bwt_merge([a[:-1] + "T", a[:-1] + "A"])
        similar = PASSES[-1][1]
        self.assertLess(unrelated, 40)
        self.assertLess(identical, 40)
        self.assertGreater(similar, 2900)


if __name__ == "__main__":
    unittest.main()
