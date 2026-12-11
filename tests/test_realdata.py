"""Tests for real-data preprocessing. Run: python -m pytest"""

import random
import tempfile
import unittest
from pathlib import Path

from realdata.preprocess import load_anchor, normalize, process_assembly
from tree_genomes import mutate
from pangenome.data.seq import random_sequence, revcomp, write_fasta


class NormalizeTests(unittest.TestCase):
    def setUp(self):
        self.anchor = load_anchor()
        rng = random.Random(1)
        self.rest = random_sequence(rng, 60_000)
        self.canonical = self.anchor + self.rest  # starts at the anchor, forward strand

    def test_anchor_is_dnaA(self):
        self.assertEqual(len(self.anchor), 1404)
        self.assertEqual(self.anchor[:3], "GTG")

    def test_recovers_rotation_and_strand(self):
        n = len(self.canonical)
        for cut in (0, 1, 700, 12_345, n - 5):
            rotated = self.canonical[cut:] + self.canonical[:cut]
            for seq, strand in ((rotated, "+"), (revcomp(rotated), "-")):
                got = normalize(seq, self.anchor)
                self.assertEqual(got.seq, self.canonical, (cut, strand))
                self.assertEqual(got.strand, strand)
                self.assertGreater(got.anchor_votes, 1000)

    def test_diverged_anchor(self):
        # a dnaA copy 3% diverged, with indels, still pins the exact start
        tail, log = mutate(self.anchor[40:], random.Random(5), 0.03)
        self.assertTrue(any(v.kind != "SNP" for v in log))
        variant = self.anchor[:40] + tail
        genome = self.rest[:20_000] + revcomp(variant) + self.rest[20_000:]
        got = normalize(genome, self.anchor)
        self.assertEqual(got.strand, "-")
        self.assertEqual(got.seq[:40], self.anchor[:40])
        self.assertEqual(len(got.seq), len(genome))
        self.assertEqual(sorted(got.seq), sorted(revcomp(genome)))

    def test_missing_anchor(self):
        got = normalize(self.rest, self.anchor)
        self.assertEqual((got.seq, got.anchor_votes, got.rotation), (self.rest, 0, 0))

    def test_process_assembly(self):
        rotated = self.canonical[30_000:] + self.canonical[:30_000]
        messy = rotated[:100] + "NNNnn" + rotated[100:].lower()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.fna"
            write_fasta(path, [("plasmid pX", "ACGT" * 500), ("chromosome", messy), ("plasmid pY", "GG" * 50)])
            p = process_assembly(path, self.anchor)
        self.assertEqual(p.seq, self.canonical)
        self.assertEqual((p.records, p.other_bases, p.ambiguous), (3, 2100, 5))
        self.assertEqual(set(p.seq), set("ACGT"))


if __name__ == "__main__":
    unittest.main()
