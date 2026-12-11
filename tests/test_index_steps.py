"""Both versions of the BWT index (pangenome.bwt.fm_index) answer exactly alike."""

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pangenome.bwt.construction.sais import sais
from pangenome.bwt.fm_index import VERSIONS, BwtIndex, PlainBwtIndex, RunLengthBwtIndex
from pangenome.bwt.stores import BLOCK, encode_runs, rank_runs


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
    def test_the_steps_and_their_parts(self):
        self.assertEqual(VERSIONS, {"baseline": PlainBwtIndex, "run_length": RunLengthBwtIndex})
        self.assertEqual(set(PlainBwtIndex.build(["ACGT", "ACGA"]).kept), {"bwt", "occ"})
        self.assertEqual(set(RunLengthBwtIndex.build(["ACGT", "ACGA"]).kept), {"runs", "start", "occ"})
        with self.assertRaises(NotImplementedError):  # the base class does not say how to keep the BWT
            BwtIndex.build(["ACGT", "ACGA"])

    def test_arrays_are_as_narrow_as_the_collection_allows(self):
        index = PlainBwtIndex.build(collection(3))
        self.assertEqual((index.doc.dtype, index.kept["occ"].dtype), (np.uint8, np.uint32))
        for width in (np.int32, np.int64):  # SA-IS works at the width of the array it is given
            text = np.array([3, 2, 3, 1, 3, 2, 0], dtype=width)
            sa = np.empty(7, dtype=width)
            sais(text, np.int64(4), sa)
            self.assertEqual(sa.tolist(), [6, 3, 5, 1, 2, 4, 0])

    def test_every_step_answers_like_the_baseline(self):
        for both in (True, False):
            genomes = collection(11)
            reads = reads_from(genomes, 12)
            base = PlainBwtIndex.build(genomes, both)
            base_votes, base_matched = base.votes(reads, 12)
            for name, kind in VERSIONS.items():
                index = kind.build(genomes, both)
                self.assertTrue(np.array_equal(index.bwt, base.bwt), name)
                self.assertTrue(np.array_equal(index.doc, base.doc), name)
                if name != "run_length":  # its checkpoints are per block of rows, not every STEP rows
                    self.assertTrue(np.array_equal(index.kept["occ"], base.kept["occ"]), name)
                self.assertEqual(index.count(""), len(base.bwt), name)
                for read in reads[:20]:
                    self.assertEqual(index.search(read[:25]), base.search(read[:25]), name)
                    self.assertEqual(index.genomes_with(read[:25]), base.genomes_with(read[:25]), name)
                votes, matched = index.votes(reads, 12)
                self.assertTrue(np.array_equal(votes, base_votes), name)
                self.assertTrue(np.array_equal(matched, base_matched), name)
                self.assertEqual(index.assign(reads, 12), base.assign(reads, 12), name)

    def test_run_length_rank(self):
        rng = np.random.default_rng(1)
        shapes = [0, 1, 5, BLOCK - 1, BLOCK, BLOCK + 1, 3 * BLOCK, 3 * BLOCK + 7]
        for n in shapes:
            for mean_run in (1, 6, 90):  # short runs, typical runs, runs longer than one byte holds
                bwt = np.repeat(rng.integers(0, 5, n + 1), rng.geometric(1 / mean_run, n + 1))[:n].astype(np.uint8)
                start = np.zeros(n // BLOCK + 1, dtype=np.uint32)
                occ = np.zeros((n // BLOCK + 1, 5), dtype=np.uint32)
                runs = encode_runs(bwt, start, occ, BLOCK)
                decoded = np.repeat(runs & 7, (runs >> 3).astype(np.int64) + 1)
                self.assertTrue(np.array_equal(decoded, bwt))
                for i in sorted(set([0, n, n // 2] + rng.integers(0, n + 1, 40).tolist())):
                    for c in range(5):
                        self.assertEqual(rank_runs((runs, start, occ, BLOCK), c, i), int(np.count_nonzero(bwt[:i] == c)))

    def test_run_length_index(self):
        genomes = collection(9) + ["ACGT" * 200]
        reads = reads_from(genomes, 10)
        base = PlainBwtIndex.build(genomes)
        index = RunLengthBwtIndex.build(genomes)
        runs = int(np.count_nonzero(base.bwt[1:] != base.bwt[:-1])) + 1
        self.assertEqual(int(np.count_nonzero(index.bwt[1:] != index.bwt[:-1])) + 1, runs)
        self.assertLess(index.kept["runs"].nbytes, base.bwt.nbytes)
        self.assertLess(index.nbytes, base.nbytes)
        with tempfile.TemporaryDirectory() as tmp:
            loaded = BwtIndex.load(index.save(Path(tmp) / "rle"))
        self.assertIsInstance(loaded, RunLengthBwtIndex)  # the file says how the BWT is kept
        self.assertTrue(np.array_equal(loaded.bwt, base.bwt))
        self.assertEqual(loaded.assign(reads, 12), base.assign(reads, 12))
        self.assertEqual(loaded.genomes_with("ACGTACGTACGT"), base.genomes_with("ACGTACGTACGT"))

    def test_save_and_load(self):
        genomes = collection(5)
        reads = reads_from(genomes, 6)
        built = PlainBwtIndex.build(genomes)
        with tempfile.TemporaryDirectory() as tmp:
            path = built.save(Path(tmp) / "index")
            self.assertEqual(path.suffix, ".npz")
            loaded = BwtIndex.load(path)
        self.assertEqual(loaded.num_genomes, built.num_genomes)
        self.assertEqual(loaded.both_strands, built.both_strands)
        fields = {"bwt": (loaded.bwt, built.bwt), "doc": (loaded.doc, built.doc),
                  "occ": (loaded.kept["occ"], built.kept["occ"]), "first": (loaded.first, built.first)}
        for field, (got, expected) in fields.items():
            self.assertTrue(np.array_equal(got, expected), field)
            self.assertEqual(got.dtype, expected.dtype, field)
        self.assertEqual(loaded.assign(reads, 12), built.assign(reads, 12))


if __name__ == "__main__":
    unittest.main()
