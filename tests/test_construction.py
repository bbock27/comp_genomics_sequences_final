"""Every builder in pangenome.bwt.construction gives the same BWT and document array."""

import random
import unittest

import numpy as np

from pangenome.bwt.construction import BUILDERS, builder_name, construct_from_genomes
from pangenome.bwt.construction.insertion import bwt_insertion
from pangenome.bwt.text import EncodedText
from shared import build_bwt  # prefix doubling, the reference the other builders are compared with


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
                for builder in BUILDERS:
                    name = builder_name(builder)
                    built = construct_from_genomes(genomes, both, builder)
                    self.assertTrue(np.array_equal(built.bwt, expected_bwt), (name, case, both))
                    self.assertTrue(np.array_equal(built.doc, expected_doc), (name, case, both))
                    self.assertEqual((built.num_genomes, built.both_strands), (len(genomes), both))

    def test_every_builder_is_listed_once(self):
        self.assertEqual(sorted(builder_name(b) for b in BUILDERS), ["insertion", "prefix_doubling", "sais"])

    def test_insertion_with_small_blocks(self):
        # blocks and groups small enough that both split many times
        for block, fanout in ((4, 4), (8, 4), (5, 7), (64, 8)):
            for case, genomes in enumerate(CASES):
                for both in (False, True):
                    expected_bwt, expected_doc = build_bwt(genomes, both)
                    built = bwt_insertion(EncodedText.from_genomes(genomes, both), block, fanout)
                    self.assertTrue(np.array_equal(built.bwt, expected_bwt), (block, fanout, case, both))
                    self.assertTrue(np.array_equal(built.doc, expected_doc), (block, fanout, case, both))




if __name__ == "__main__":
    unittest.main()
