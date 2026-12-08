"""Tests for the colored de Bruijn graph similarity. Run: python -m pytest"""

import random
import unittest

import numpy as np

from pangenome.scoring import spearman
from pangenome.colored_debruijn.graph import build_graph
from pangenome.colored_debruijn.similarity import color_patterns, measures, shared_kmers, similarity_debruijn
from archive.old_simulator.genomes import pairwise_truth, simulate_tree_collection
from sequences.seq import random_sequence


def kmer_set(genome, k):
    return {genome[i : i + k] for i in range(len(genome) - k + 1)}


class DebruijnSimilarityTests(unittest.TestCase):
    def test_shared_counts_match_set_intersections(self):
        rng = random.Random(2)
        for trial in range(40):
            k = rng.randint(1, 6)
            base = random_sequence(rng, rng.randint(1, 60))
            genomes = [base]
            for _ in range(rng.randint(1, 5)):
                if rng.random() < 0.5:
                    genomes.append("".join(c if rng.random() > 0.15 else rng.choice("ACGT") for c in base))
                else:
                    genomes.append(random_sequence(rng, rng.randint(1, 60)))
            colors, _edges = build_graph(genomes, k)
            res = measures(shared_kmers(color_patterns(colors), len(genomes)))
            sets = [kmer_set(g, k) for g in genomes]
            for a in range(len(genomes)):
                for b in range(len(genomes)):
                    both, either = len(sets[a] & sets[b]), len(sets[a] | sets[b])
                    self.assertEqual(res["shared"][a, b], both, (genomes, k, a, b))
                    self.assertEqual(res["union"][a, b], either, (genomes, k, a, b))
                    if either:
                        self.assertAlmostEqual(res["similarity"][a, b], both / either)

    def test_identical_and_unrelated(self):
        a = random_sequence(random.Random(3), 5_000)
        b = random_sequence(random.Random(4), 5_000)
        res = similarity_debruijn([a, a, b], k=21)
        self.assertEqual(res["similarity"][0, 1], 1.0)
        self.assertEqual(res["similarity"][0, 2], 0.0)
        self.assertEqual(res["similarity"][0, 0], 1.0)
        self.assertEqual(res["nodes"], 2 * (5_000 - 21 + 1))

    def test_tracks_true_distance_on_a_tree(self):
        ref = random_sequence(random.Random(5), 30_000)
        genomes, logs = simulate_tree_collection(ref, 8, 0.02, seed=7, height=3, variation=0.8)
        res = similarity_debruijn(genomes, k=21)
        truth = np.zeros((8, 8))
        for row in pairwise_truth(logs, len(ref)):
            truth[row["genome_a"], row["genome_b"]] = truth[row["genome_b"], row["genome_a"]] = row["distance"]
        iu = np.triu_indices(8, 1)
        # more similar pairs are truly closer
        self.assertLess(spearman(res["similarity"][iu], truth[iu]), -0.95)


if __name__ == "__main__":
    unittest.main()
