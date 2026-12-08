"""Tests for reading ALF runs downstream. Run: python -m pytest

The runs here are written by hand in ALF's layout, so ALF itself is not needed.
"""

import random
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from alfsim.cli import main as alfsim_main
from alfsim.ingest import (
    alignment_counts, alignment_distances, find_run, leaf_distances, load_genomes, read_tree, tree_distances,
    true_distances,
)
from sequences.collection import load_collection
from sequences.seq import random_sequence, read_fasta, write_fasta

from pangenome.scoring import evaluate
from sequences.collection import load_truth, read_genomes

TREE = "((SE001:1,SE002:2):3,SE003:10):0;"  # PAM units
ALIGNMENTS = {  # locus -> rows of species 1, 2, 3
    1: ["ACGTACGT", "ACGTACGA", "AC--ACGT"],
    2: ["AAAA-", "AAAAT", "CAAA-"],
}


def write_run(run: Path, alignments: dict = ALIGNMENTS, tree: str = TREE) -> None:
    """A three-species ALF run: DB/, MSA/, RealTree.nwk."""
    (run / "DB").mkdir(parents=True)
    (run / "MSA").mkdir()
    (run / "RealTree.nwk").write_text(tree + "\n")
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
                col = load_collection(directory, 2)
                self.assertEqual(col.genomes, ["ACGTACGTAAAA", "ACGTACGAAAAAT"])

    def test_alf_files_are_left_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "c" / "alf"
            write_run(run)
            before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
            load_collection(run.parent)
            true_distances(run, 3)
            self.assertEqual({p: p.read_bytes() for p in run.rglob("*") if p.is_file()}, before)


class TruthTests(unittest.TestCase):
    def test_leaf_distances_are_path_lengths(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tree.nwk"
            path.write_text("((A:1,B:2)x:3,(C:4,D:5):6,E:7);")
            got = leaf_distances(read_tree(path), ["A", "B", "D", "E"])
        self.assertEqual(got, [[0, 3, 15, 11], [3, 0, 16, 12], [15, 16, 0, 18], [11, 12, 18, 0]])
        with self.assertRaises(ValueError):
            leaf_distances(read_tree(io.StringIO("(A:1,B:2);")), ["A", "Z"])

    def test_tree_distances_are_path_lengths_per_site(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(Path(tmp))
            got = np.array(tree_distances(Path(tmp), 3))
        self.assertTrue(np.allclose(got, [[0, 0.03, 0.14], [0.03, 0, 0.15], [0.14, 0.15, 0]]))

    def test_alignment_distances(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(Path(tmp))
            differing, compared, used = alignment_counts(Path(tmp), 3)
            got = alignment_distances(Path(tmp), 3)
        # pair (1, 2): one mismatch in locus 1, one base against a gap in locus 2, 13 columns
        self.assertEqual((differing[0, 1], compared[0, 1], used[0, 1]), (2, 13, 2))
        # pair (1, 3): two gap columns in locus 1, one mismatch in locus 2; the last column of
        # locus 2 is a gap in both and is not compared
        self.assertEqual((differing[0, 2], compared[0, 2]), (3, 12))
        self.assertAlmostEqual(got[0, 1], 2 / 13)
        self.assertTrue(np.array_equal(got, got.T))

    def test_loci_without_one_row_per_genome_are_skipped(self):
        rows = dict(ALIGNMENTS)
        with tempfile.TemporaryDirectory() as tmp:
            write_run(Path(tmp), rows)
            # locus 2: species 3 lost it, species 1 has two copies
            write_fasta(Path(tmp) / "MSA" / "MSA_2_dna.fa",
                        [("S001/00002", "AAAA-"), ("S001/00003", "AAAAC"), ("S002/00002", "AAAAT")], width=0)
            _, compared, used = alignment_counts(Path(tmp), 3)
        self.assertEqual((compared[0, 1], used[0, 1]), (8, 1))
        self.assertEqual(used[1, 2], 1)

    def test_auto_falls_back_to_the_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            write_run(run)
            self.assertEqual(true_distances(run, 3)[1], "alignment")
            self.assertEqual(true_distances(run, 3, "tree")[1], "tree")
            for path in (run / "MSA").iterdir():
                path.unlink()
            self.assertEqual(true_distances(run, 3)[1], "tree")


class SimilarityIngestTests(unittest.TestCase):
    def test_truth_and_genomes_from_an_alf_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(Path(tmp) / "c" / "alf")
            collection = str(Path(tmp) / "c")
            self.assertEqual(len(read_genomes(collection, None)), 3)
            truth, kind = load_truth(collection, 3)
            self.assertEqual(kind, "alignment")
            ev = evaluate(truth, collection)
            self.assertEqual((ev["pairs"], ev["truth"], ev["nearest"]), (3, "alignment", 3))
            self.assertAlmostEqual(ev["spearman"], 1.0)
            self.assertIsNone(load_truth(tmp, 3))


class SamplesTests(unittest.TestCase):
    def test_reads_and_queries_from_an_alf_run(self):
        rng = random.Random(3)
        base = random_sequence(rng, 3000)
        other = base[:1500] + random_sequence(rng, 1500)
        rows = {1: [base[:1500], base[:1500], base[:1500]], 2: [base[1500:], base[1500:], other[1500:]]}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "c"
            write_run(out / "alf", rows)
            before = sorted(p.name for p in (out / "alf").rglob("*"))
            alfsim_main(["samples", "--collection", str(out), "--copies", "2", "--num-reads", "40",
                         "--num-queries", "5"])
            self.assertEqual(sorted(p.name for p in (out / "alf").rglob("*")), before)
            self.assertEqual(sorted(p.name for p in out.iterdir() if p.is_dir()), ["alf", "n002", "n003"])
            genomes = load_collection(out).genomes
            lines = (out / "n003" / "reads_err0.tsv").read_text().splitlines()
            reads = dict(read_fasta(out / "n003" / "reads_err0.fasta"))
            self.assertEqual(len(lines), 41)
            for (header, seq), line in zip(reads.items(), lines[1:]):
                _, genome, offset, _, length, _, ref_offset, present, source = line.split("\t")
                self.assertEqual(genomes[int(genome[1:])][int(offset):int(offset) + int(length)], seq)
                self.assertEqual(ref_offset, "-1")
                expected = [f"g{i:03d}" for i, g in enumerate(genomes) if seq in g]
                self.assertEqual(present.split(","), expected)
                self.assertEqual(source, present)
            classes = {line.split("\t")[1] for line in (out / "n003" / "queries.tsv").read_text().splitlines()[1:]}
            self.assertEqual(classes, {"present", "mutated", "random"})


if __name__ == "__main__":
    unittest.main()
