# Results

One folder per experiment, written by `python -m experiments.NAME`, all from the code as it is now (ALF genomes, both strands indexed).

| Folder | Holds |
|---|---|
| `similarity_accuracy/` | `accuracy.tsv`: both similarity measures against the true distance at eight divergences |
| `similarity_cost/` | `scaling.tsv`: time and memory of four ways to compute similarity; `cores.tsv`: the sweep and the pairwise method on several cores (16 genomes of 100 kb, a 10-core MacBook Pro) |
| `read_assignment/` | `assignment.tsv`: both methods on the same reads |
| `held_out_reads/` | `held_out.tsv`: reads from a genome left out of the index |
| `real_genomes/` | real E. coli genomes: similarity, read assignment and held-out reads; `reference.tsv` is skani's output, kept so the rest runs without skani |
| `bwt_construction/` | `construction.tsv`: the three builders; `dropped_builders.tsv`: the same measurements of five builders that were removed (merge, compact SA-IS, bucket sort, DC3, prefix-free parsing) |
| `index_steps/` | `steps.tsv`: each step of the BWT index against ropebwt3; `first_version.tsv`: the same measurements of the first index, with 64-bit integers throughout, which is no longer in the code |
| `debruijn_graph/` | k sweep and growth of the graph (small collections) |

The graph rows of `read_assignment/`, `held_out_reads/`, `real_genomes/` and `similarity_accuracy/` were measured with a packed array version of the graph that has since been removed. It gave the same answers as the graph in the code (the tests compared them), so the accuracy columns stand; the graph's `build_seconds`, `assign_seconds` and `seconds` are those of the removed version and the current graph is much slower. `real_genomes/` cannot be rerun on a 16 GB machine with the current graph: 50 genomes have 25.7 million k-mers at about 570 bytes each.

`similarity_cost/scaling.tsv` joins two earlier runs: the graph and the SA-IS sweep were measured in one session, the prefix-doubling sweep and the pairwise method in another, on the same collections.
