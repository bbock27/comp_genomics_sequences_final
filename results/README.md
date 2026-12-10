# Results

One folder per experiment or tool, all from the code as it is now (ALF genomes, both strands indexed). Earlier results (old simulator, forward strand, the midpoint figures) are in `archive/results/`.

| Folder | Written by | Notes |
|---|---|---|
| `accuracy_stress_alf/` | `experiments.accuracy_stress` | |
| `read_assignment/` | `experiments.read_assignment` | both methods on the same reads |
| `held_out_reads/` | `experiments.held_out_reads` | reads from a genome left out of the index |
| `bwt_construction/` | `experiments.bwt_construction` | |
| `ropebwt3_comparison/` | `experiments.ropebwt3_comparison` | `steps.tsv`; `comparison.tsv` is the first, baseline-only run |
| `debruijn_colored_alf/` | `experiments.debruijn_colored` | small collections only so far; both-strand graph except the k sweep |
| `bwt_similarity_scaling_alf/` | `experiments.bwt_similarity_scaling` | |
| `bwt_similarity_parallel_comparison/` | `experiments.bwt_similarity_parallel` | small collection only so far |
| `real_ecoli_pathogen_detection/` | not produced by a script in this repository | |

The tools write here when run without `--out`: `bwt_similarity/` (and `bwt_similarity_<method>/` for the other methods), `bwt_read_assignment/`, `debruijn_similarity/`, `debruijn_read_assignment/`.
