"""Tests for loading genomes, true distances and reads from an ALF run. Run: python -m pytest

The runs here are written by hand in ALF's layout, so ALF does not have to be installed.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pangenome.data.alf_run import find_run, load_genomes, true_distances
from pangenome.data.collection import load_collection, load_truth, read_genomes
from pangenome.data.seq import write_fasta
from pangenome.scoring import agreement

ALIGNMENTS = {  # locus -> rows of species 1, 2, 3
    1: ["ACGTACGT", "ACGTACGA", "AC--ACGT"],
    2: ["AAAA-", "AAAAT", "CAAA-"],
}


def write_run(run, alignments=ALIGNMENTS):
    """Write the DB/ and MSA/ folders of an ALF run, one species per alignment row."""
    (run / "DB").mkdir(parents=True)
    (run / "MSA").mkdir()
    species = len(next(iter(alignments.values())))
    for s in range(species):
        records = [(f"G{locus}_SE{s + 1:03d}, sequence type: dna, locus: {locus}", rows[s].replace("-", ""))
                   for locus, rows in sorted(alignments.items())]
        write_fasta(run / "DB" / f"SE{s + 1:03d}_dna.fa", records, width=0)
        write_fasta(run / "DB" / f"SE{s + 1:03d}_aa.fa", [("ignored", "AAA")])
    for locus, rows in alignments.items():
        write_fasta(run / "MSA" / f"MSA_{locus}_dna.fa",
                    [(f"S{s + 1:03d}/{locus:05d}", row) for s, row in enumerate(rows)], width=0)


class LoaderTests(unittest.TestCase):
    def test_find_run_accepts_run_and_wrapper(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(Path(tmp) / "d0.01" / "alf")
            self.assertEqual(find_run(Path(tmp) / "d0.01"), Path(tmp) / "d0.01" / "alf")
            self.assertEqual(find_run(Path(tmp) / "d0.01" / "alf"), Path(tmp) / "d0.01" / "alf")
            self.assertIsNone(find_run(tmp))

    def test_genomes_are_loci_joined_in_species_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "alf"
            write_run(run)
            self.assertEqual(load_genomes(run), ["ACGTACGTAAAA", "ACGTACGAAAAAT", "ACACGTCAAA"])
            self.assertEqual(load_genomes(run, 2), ["ACGTACGTAAAA", "ACGTACGAAAAAT"])
            with self.assertRaises(ValueError):
                load_genomes(run, 4)

    def test_load_collection_reads_an_alf_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(Path(tmp) / "c" / "alf")
            for directory in (Path(tmp) / "c", Path(tmp) / "c" / "alf"):
                self.assertEqual(load_collection(directory, 2), ["ACGTACGTAAAA", "ACGTACGAAAAAT"])

    def test_alf_files_are_left_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "c" / "alf"
            write_run(run)
            before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
            load_collection(run.parent)
            true_distances(run, 3)
            self.assertEqual({p: p.read_bytes() for p in run.rglob("*") if p.is_file()}, before)


class TruthTests(unittest.TestCase):
    def test_true_distances(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(Path(tmp))
            got = true_distances(Path(tmp), 3)
            first_two = true_distances(Path(tmp), 2)
        # pair (1, 2): one mismatch in locus 1, one base against a gap in locus 2, 13 columns
        self.assertAlmostEqual(got[0, 1], 2 / 13)
        # pair (1, 3): two gap columns in locus 1, one mismatch in locus 2; the last column of
        # locus 2 is a gap in both and is not compared
        self.assertAlmostEqual(got[0, 2], 3 / 12)
        self.assertTrue(np.array_equal(got, got.T))
        self.assertEqual(got[0, 0], 0)
        self.assertTrue(np.array_equal(first_two, got[:2, :2]))


class SimilarityIngestTests(unittest.TestCase):
    def test_truth_and_genomes_from_an_alf_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(Path(tmp) / "c" / "alf")
            collection = str(Path(tmp) / "c")
            self.assertEqual(len(read_genomes(collection, None)), 3)
            truth = load_truth(collection, 3)
            self.assertEqual(truth.shape, (3, 3))
            correlation, nearest = agreement(truth, truth)
            self.assertEqual(nearest, 3)
            self.assertAlmostEqual(correlation, 1.0)
            self.assertIsNone(load_truth(tmp, 3))


if __name__ == "__main__":
    unittest.main()
