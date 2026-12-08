"""Every step of pangenome.bwt.index answers exactly like the baseline index."""

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pangenome.bwt.construction import build_bwt_sais, build_bwt_sais32
from pangenome.bwt.index import LATEST, STEPS, FMIndex, index_class
from pangenome.bwt.index.run_length import BLOCK, RunLengthIndex, encode_runs, rank_runs
from pangenome.bwt.index.stored import StoredIndex


def collection(seed: int, count: int = 5, length: int = 600) -> list[str]:
    rng = random.Random(seed)
    root = [rng.choice("ACGT") for _ in range(length)]
    genomes = []
    for _ in range(count):
        copy = list(root)
        for _ in range(length // 40):
            copy[rng.randrange(length)] = rng.choice("ACGT")
        genomes.append("".join(copy[: length - rng.randrange(20)]))
    genomes.append("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAA")  # one long run
    genomes.append(genomes[0])                       # an exact duplicate
    return genomes


def reads_from(genomes: list[str], seed: int, count: int = 60) -> list[str]:
    rng = random.Random(seed)
    reads = []
    for i in range(count):
        g = genomes[rng.randrange(len(genomes))]
        start = rng.randrange(max(1, len(g) - 50))
        read = list(g[start:start + 50])
        if i % 3 == 0 and read:
            read[len(read) // 2] = rng.choice("ACGT")
        reads.append("".join(read))
    reads.append("ACGTNNACGT")
    return reads


class TestIndexSteps(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(list(STEPS)[0], "baseline")
        self.assertIs(STEPS["baseline"], FMIndex)
        self.assertIs(index_class("stored"), StoredIndex)
        self.assertIs(index_class(LATEST), RunLengthIndex)
        with self.assertRaises(ValueError):
            index_class("nope")

    def test_sais32_matches_sais(self):
        for both in (False, True):
            for seed in range(4):
                genomes = collection(seed)
                bwt, doc = build_bwt_sais(genomes, both)
                bwt32, doc32 = build_bwt_sais32(genomes, both)
                self.assertTrue(np.array_equal(bwt, bwt32))
                self.assertTrue(np.array_equal(doc, doc32))
        bwt, doc = build_bwt_sais32(["A"], False)
        self.assertEqual(bwt.tolist(), [1, 0])

    def test_every_step_answers_like_the_baseline(self):
        for both in (True, False):
            genomes = collection(11)
            reads = reads_from(genomes, 12)
            base = FMIndex.build(genomes, both)
            base_votes, base_matched = base.votes(reads, 12)
            for name, cls in STEPS.items():
                index = cls.build(genomes, both)
                self.assertTrue(np.array_equal(index.bwt, base.bwt), name)
                self.assertTrue(np.array_equal(index.doc, base.doc), name)
                if name != "run_length":  # its checkpoints are per block of rows, not every STEP rows
                    self.assertTrue(np.array_equal(index.occ, base.occ), name)
                self.assertEqual(index.count(""), len(base.bwt), name)
                for read in reads[:20]:
                    self.assertEqual(index.search(read[:25]), base.search(read[:25]), name)
                    self.assertEqual(index.genomes_with(read[:25]), base.genomes_with(read[:25]), name)
                votes, matched = index.votes(reads, 12)
                self.assertTrue(np.array_equal(votes, base_votes), name)
                self.assertTrue(np.array_equal(matched, base_matched), name)
                self.assertEqual(index.assign(reads, 12), base.assign(reads, 12), name)

    def test_steps_are_narrower(self):
        genomes = collection(3)
        self.assertEqual(FMIndex.build(genomes).doc.dtype, np.int64)
        self.assertEqual(index_class("narrow_doc").build(genomes).doc.dtype, np.uint8)
        self.assertEqual(index_class("narrow_doc").build(genomes).occ.dtype, np.int64)
        self.assertEqual(index_class("narrow_occ").build(genomes).occ.dtype, np.uint32)

    def test_run_length_rank(self):
        rng = np.random.default_rng(1)
        shapes = [0, 1, 5, BLOCK - 1, BLOCK, BLOCK + 1, 3 * BLOCK, 3 * BLOCK + 7]
        for n in shapes:
            for mean_run in (1, 6, 90):  # short runs, typical runs, runs longer than one byte holds
                bwt = np.repeat(rng.integers(0, 5, n + 1), rng.geometric(1 / mean_run, n + 1))[:n].astype(np.uint8)
                runs, start, occ = encode_runs(bwt, BLOCK)
                decoded = np.repeat(runs & 7, (runs >> 3).astype(np.int64) + 1)
                self.assertTrue(np.array_equal(decoded, bwt))
                for i in sorted(set([0, n, n // 2] + rng.integers(0, n + 1, 40).tolist())):
                    for c in range(5):
                        self.assertEqual(rank_runs((runs, start, occ, BLOCK), c, i), int(np.count_nonzero(bwt[:i] == c)))

    def test_run_length_index(self):
        genomes = collection(9) + ["ACGT" * 200]
        reads = reads_from(genomes, 10)
        base = FMIndex.build(genomes)
        index = RunLengthIndex.build(genomes)
        self.assertEqual(index.num_runs(), int(np.count_nonzero(base.bwt[1:] != base.bwt[:-1])) + 1)
        self.assertLess(index.runs.nbytes, base.bwt.nbytes)
        with tempfile.TemporaryDirectory() as tmp:
            loaded = RunLengthIndex.load(index.save(Path(tmp) / "rle"))
            with self.assertRaises(ValueError):
                StoredIndex.load(Path(tmp) / "rle.npz")
        self.assertTrue(np.array_equal(loaded.bwt, base.bwt))
        self.assertEqual(loaded.assign(reads, 12), base.assign(reads, 12))
        self.assertEqual(loaded.genomes_with("ACGTACGTACGT"), base.genomes_with("ACGTACGTACGT"))

    def test_save_and_load(self):
        genomes = collection(5)
        reads = reads_from(genomes, 6)
        built = StoredIndex.build(genomes)
        with tempfile.TemporaryDirectory() as tmp:
            path = built.save(Path(tmp) / "index")
            self.assertEqual(path.suffix, ".npz")
            loaded = StoredIndex.load(path)
        self.assertEqual(loaded.num_genomes, built.num_genomes)
        self.assertEqual(loaded.both_strands, built.both_strands)
        for field in ("bwt", "doc", "occ", "first"):
            self.assertTrue(np.array_equal(getattr(loaded, field), getattr(built, field)), field)
            self.assertEqual(getattr(loaded, field).dtype, getattr(built, field).dtype, field)
        self.assertEqual(loaded.assign(reads, 12), built.assign(reads, 12))


if __name__ == "__main__":
    unittest.main()
