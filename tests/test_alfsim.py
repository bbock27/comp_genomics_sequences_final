"""Tests for the ALF wrapper. Run: python -m pytest

The tests that run ALF itself are skipped until 'python -m alfsim install' has been run.
"""

import random
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from alfsim.alf import (
    AlfError, AlfParams, alf_home, base_frequencies, darwin_binary, locus_id, render_params, split_loci,
    write_root_db,
)
from alfsim.cli import main
from sequences.seq import random_sequence, read_fasta, write_fasta


def alf_installed() -> bool:
    try:
        darwin_binary(ROOT / alf_home())
    except AlfError:
        return False
    return True


class RootGenomeTests(unittest.TestCase):
    def test_loci_rebuild_the_sequence(self):
        seq = random_sequence(random.Random(1), 12_345)
        for length in (1, 100, 5000, 12_345, 50_000):
            loci = split_loci(seq, length)
            self.assertEqual("".join(bases for _, bases in loci), seq, length)
            for start, bases in loci:
                self.assertEqual(seq[start:start + len(bases)], bases)

    def test_short_tail_joins_previous_locus(self):
        self.assertEqual([len(b) for _, b in split_loci("A" * 1040, 100)], [100] * 9 + [140])
        self.assertEqual([len(b) for _, b in split_loci("A" * 1060, 100)], [100] * 10 + [60])

    def test_root_db_records(self):
        loci = split_loci("ACGTACGTAC", 4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "root.db"
            write_root_db(path, loci)
            lines = path.read_text().splitlines()
        self.assertEqual(lines[0], "<5LETTERNAME>ROOTG</5LETTERNAME>")
        self.assertEqual(lines[3], f"<E><ID>{locus_id(0, 0, 4)}</ID><SEQ>AAA</SEQ><DNA>ACGT</DNA></E>")
        self.assertEqual(len(lines), 3 + len(loci))

    def test_base_frequencies(self):
        self.assertEqual(base_frequencies("AACG"), [0.5, 0.25, 0.25, 0.0])


class ParamsTests(unittest.TestCase):
    def test_random_tree_file(self):
        text = render_params(AlfParams(root_db="/x/root.db", species=8, divergence=0.02, seed=7))
        for line in ("SetRand(7):", "realorganism := '/x/root.db':", "unitIsPam := false:", "treeType := 'BDTree':",
                     "NSpecies := 8:", "mutRate := 0.02:", "scaleTree := true:",
                     "indelModels := [IndelModel(0.125, 'GEOM', [0.5], 10)]:",
                     "simOutput := {'Fasta', 'Newick', 'MSA', NULL}:"):
            self.assertIn(line, text)

    def test_custom_tree_and_no_indels(self):
        text = render_params(AlfParams(root_db="root.db", tree_file="/x/tree.nwk", indel_rate=0))
        self.assertIn("treeType := 'Custom':", text)
        self.assertIn("treeFile := '/x/tree.nwk':", text)
        self.assertIn("indelModels := [IndelModel(0)]:", text)
        self.assertNotIn("NSpecies", text)

    def test_bad_values_are_rejected(self):
        for bad in ({"subst_model": "JC69"}, {"subst_params": [1.0]}, {"indel_params": [1.0, 2.0]},
                    {"frequencies": [0.5, 0.5, 0.5, 0.5]}, {"species": 1}, {"divergence": 0},
                    {"root_db": "it's.db"}):
            with self.assertRaises(ValueError, msg=bad):
                AlfParams(**{"root_db": "root.db", **bad})


@unittest.skipUnless(alf_installed(), "ALF is not installed (python -m alfsim install)")
class AlfRunTests(unittest.TestCase):
    def run_alf(self, out: Path, *extra: str) -> Path:
        ref = out.parent / "ref.fasta"
        write_fasta(ref, [("ref", random_sequence(random.Random(5), 6000))])
        main(["genomes", "--reference", str(ref), "--locus-length", "1000", "--species", "4",
              "--alf-home", str(ROOT / alf_home()), "--out", str(out), *extra])
        return out / "alf"

    def test_output_is_alf_native_and_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = self.run_alf(Path(tmp) / "a", "--divergence", "0.02")
            second = self.run_alf(Path(tmp) / "b", "--divergence", "0.02")
            files = sorted(p.name for p in (first / "DB").glob("*_dna.fa"))
            self.assertEqual(files, [f"SE{i:03d}_dna.fa" for i in range(1, 5)])
            for name in files:
                records = read_fasta(first / "DB" / name)
                self.assertEqual(len(records), 6)
                self.assertTrue(set("".join(seq for _, seq in records)) <= set("ACGT"))
                self.assertEqual((first / "DB" / name).read_text(), (second / "DB" / name).read_text())
            self.assertTrue((first / "RealTree.nwk").exists())
            self.assertEqual(len(list((first / "MSA").glob("MSA_*_dna.fa"))), 6)

    def test_no_indels_keeps_lengths(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.run_alf(Path(tmp) / "a", "--indel-rate", "0")
            for path in (run / "DB").glob("*_dna.fa"):
                self.assertEqual([len(seq) for _, seq in read_fasta(path)], [1000] * 6)

    def test_existing_run_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_alf(Path(tmp) / "a")
            with self.assertRaises(SystemExit):
                self.run_alf(Path(tmp) / "a")


if __name__ == "__main__":
    unittest.main()
