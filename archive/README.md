# Archive

Kept as a record. Nothing in the current project depends on this folder, except that some tests use the old simulator to make small collections with a known truth.

| Folder | What it is |
|---|---|
| `old_simulator/` | the first, in-house genome simulator, replaced by ALF. `python -m archive.old_simulator -h` |
| `midpoint/` | the scripts behind the midpoint presentation. `python -m archive.midpoint.midpoint_figures plot` redraws its figures from the saved measurements |
| `results/` | everything computed with them |

In `results/`:

| Folder | Contents |
|---|---|
| `midpoint_figures/`, `midpoint_figures_all_methods/` | the figures presented at the midpoint, with their measurements |
| `accuracy_stress_old_simulator/`, `debruijn_colored_old_simulator/`, `bwt_similarity_scaling_old_simulator/` | the experiments of those names, run on old-simulator genomes with a forward-strand BWT |
| `bwt_similarity/`, `bwt_similarity_sais/`, `bwt_similarity_parallel/`, `bwt_similarity_naive/`, `bwt_similarity_naive_parallel/`, `debruijn_similarity/` | results of the similarity tools from before reverse complements were indexed: old-simulator collections (`old_synthetic_*`) and real E. coli (`real_ecoli_*`) |
| `bwt_similarity_parallel_comparison/` | the parallel comparison on old-simulator collections |

The old simulator's data is in `data/old_synthetic` and `data/old_synthetic_small` (not tracked). Measurement tables here record collection paths as they were when measured (`data/synthetic/...`).
