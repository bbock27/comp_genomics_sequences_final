"""Tests for the ALF wrapper. Run: python -m pytest

The tests that run ALF itself are skipped until ALF is in alf_tools/ (see alfsim/README.md).
"""

import random
import tempfile
import unittest
from pathlib import Path

from alfsim.cli import (DEFAULT_REFERENCE, base_frequencies, darwin_binary, locus_id, make_genomes, parameter_file, split_loci,
                        write_root_db)
from pangenome.data.seq import random_sequence, read_fasta


def alf_installed():
    try:
        darwin_binary()
    except SystemExit:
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

    def test_parameter_file(self):
        text = parameter_file("/x/root.db", [0.1, 0.2, 0.3, 0.4], species=8, divergence=0.02, seed=7)
        for line in ("SetRand(7):", "realorganism := '/x/root.db':", "unitIsPam := false:", "NSpecies := 8:",
                     "mutRate := 0.02:", "substModels := [SubstitutionModel('HKY', [2, 1], [0.1, 0.2, 0.3, 0.4], true)]:",
                     "simOutput := {'Fasta', 'Newick', 'MSA', NULL}:"):
            self.assertIn(line, text.splitlines())


@unittest.skipUnless(alf_installed() and Path(DEFAULT_REFERENCE).exists(),
                     "ALF or the reference genome is missing (see alfsim/README.md)")
class AlfRunTests(unittest.TestCase):
    def run_alf(self, out):
        return make_genomes(12_000, 4, 0.02, 0, out)  # first 12 kb of the reference, which is two loci (the 2 kb tail joins the second)

    def test_output_is_alf_native_and_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = self.run_alf(Path(tmp) / "a")
            second = self.run_alf(Path(tmp) / "b")
            files = sorted(p.name for p in (first / "DB").glob("*_dna.fa"))
            self.assertEqual(files, [f"SE{i:03d}_dna.fa" for i in range(1, 5)])
            for name in files:
                records = read_fasta(first / "DB" / name)
                self.assertEqual(len(records), 2)
                self.assertTrue(set("".join(seq for _, seq in records)) <= set("ACGT"))
                self.assertEqual((first / "DB" / name).read_text(), (second / "DB" / name).read_text())
            self.assertTrue((first / "RealTree.nwk").exists())
            self.assertEqual(len(list((first / "MSA").glob("MSA_*_dna.fa"))), 2)

    def test_existing_run_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_alf(Path(tmp) / "a")
            with self.assertRaises(SystemExit):
                self.run_alf(Path(tmp) / "a")


if __name__ == "__main__":
    unittest.main()
