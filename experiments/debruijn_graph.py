"""The colored de Bruijn graph on its own: how k changes it, and how it grows as genomes are added.

    python -m experiments.debruijn_graph          # a few minutes
    python -m experiments.debruijn_graph --plot   # only redraw the figures

Uses the two 100 kb ALF collections (data/alf_small, 16 genomes each). The
growth part also uses 16 unrelated random genomes of 100 kb as a control.

k sweep   For each k from 7 to 63: nodes (distinct canonical k-mers), edges,
          branching nodes (more than two neighbors, so more than one way on
          from at least one side), build time, and the accuracy of the
          similarity (shared k-mers / all k-mers of a pair). Accuracy is the
          Spearman rank correlation between the similarity and the true
          distance of the 120 pairs, sign flipped so that 1 is perfect. Both
          strands, like every other experiment.
growth    Graph nodes (k = 31, both strands) and BWT runs (both strands) as
          genomes are added one at a time. Nodes and runs are different
          units, so the figure plots each relative to its value for one
          genome, next to the total length.

Writes results/debruijn_graph/k_sweep.tsv, growth.tsv, k_sweep.png and growth.png.
"""

import argparse
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pangenome.scoring import spearman
from pangenome.data.collection import load_truth, read_genomes
from pangenome.data.seq import random_genomes
from pangenome.bwt.construction import construct_from_genomes
from pangenome.debruijn.graph import DebruijnGraph, build_graph
from pangenome.debruijn.similarity import color_patterns, measures, shared_kmers

from .helpers import SEED, K, read_table, write_table

OUT = "results/debruijn_graph"
COLLECTIONS = {"d0.001": "data/alf_small/d0.001", "d0.01": "data/alf_small/d0.01"}
TITLES = {"d0.001": "0.1% divergence", "d0.01": "1% divergence", "control": "Unrelated random genomes"}
K_SWEEP = [7, 9, 11, 13, 15, 21, 31, 41, 51, 63]


def k_sweep():
    rows = []
    for name, directory in COLLECTIONS.items():
        genomes = read_genomes(directory, None)
        d = len(genomes)
        truth = load_truth(directory, d)
        pairs = np.triu_indices(d, 1)
        for k in K_SWEEP:
            start = time.perf_counter()
            colors, edges = build_graph(genomes, k)
            seconds = time.perf_counter() - start
            ends = 0  # every edge is in the neighbor sets of both its nodes, a loop in one
            loops = 0
            branching = 0
            for kmer, neighbors in edges.items():
                ends += len(neighbors)
                loops += kmer in neighbors
                if len(neighbors) > 2:
                    branching += 1
            similarity = measures(shared_kmers(color_patterns(colors), d))["similarity"][pairs]
            accuracy = -spearman(similarity, truth[pairs])
            rows.append({"collection": name, "k": k, "nodes": len(colors), "edges": (ends + loops) // 2,
                         "branching_nodes": branching, "build_seconds": round(seconds, 3),
                         "min_similarity": float(similarity.min()), "max_similarity": float(similarity.max()),
                         "spearman": round(accuracy, 4)})
            print(f"k sweep  {name}  k={k:2d}  {len(colors)} nodes  {branching} branching  Spearman {accuracy:.3f}",
                  flush=True)
    write_table(OUT + "/k_sweep.tsv", rows)


def growth():
    rows = []
    collections = {name: read_genomes(directory, None) for name, directory in COLLECTIONS.items()}
    collections["control"] = random_genomes(100_000, 16, SEED)
    for name, genomes in collections.items():
        colors = DebruijnGraph.build(genomes, K).colors  # k-mer -> the genomes that have it
        first_seen = [0] * len(genomes)  # k-mers whose first genome is j
        for members in colors.values():
            first_seen[min(members)] += 1
        nodes = 0
        bases = 0
        for j in range(len(genomes)):
            nodes += first_seen[j]  # nodes of the graph of the first j + 1 genomes
            bases += len(genomes[j])
            runs = construct_from_genomes(genomes[:j + 1], True).runs
            rows.append({"collection": name, "genomes": j + 1, "bases": bases, "nodes": nodes, "runs": runs})
        print(f"growth  {name}  {nodes} nodes, {runs} runs", flush=True)
    write_table(OUT + "/growth.tsv", rows)


def plot_k_sweep():
    table = read_table(OUT + "/k_sweep.tsv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panels = [("nodes", "Nodes (distinct k-mers)"), ("branching_nodes", "Branching nodes"),
              ("spearman", "Accuracy of the similarity (Spearman)")]
    for ax, (column, title) in zip(axes, panels):
        for name in COLLECTIONS:
            mine = table[table["collection"] == name]
            ax.plot(mine["k"], mine[column], marker="o", label=TITLES[name])
        if column != "spearman":
            ax.set_yscale("log")
        ax.set_xticks([7, 15, 21, 31, 41, 51, 63])
        ax.set_xlabel("k")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT + "/k_sweep.png", dpi=200)
    print(f"wrote {OUT}/k_sweep.png")


def plot_growth():
    table = read_table(OUT + "/growth.tsv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, name in zip(axes, TITLES):
        mine = table[table["collection"] == name]
        # everything relative to its value for one genome
        for column, label, style in [("bases", "Total length", "k--"), ("nodes", "de Bruijn graph nodes", "o-"),
                                     ("runs", "BWT runs", "s-")]:
            ax.plot(mine["genomes"], mine[column] / mine[column].iloc[0], style, markersize=4, label=label)
        ax.set_xlabel("Genomes in the collection")
        ax.set_title(TITLES[name])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Relative to one genome")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT + "/growth.png", dpi=200)
    print(f"wrote {OUT}/growth.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true", help="only redraw the figures from the saved tables")
    args = parser.parse_args()
    if not args.plot:
        k_sweep()
        growth()
    plot_k_sweep()
    plot_growth()
