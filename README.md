# comp_genomics_sequences_final

Pangenome indexing of near-identical genomes: which genomes are similar, and which genomes a read belongs to.

Mid-point check slides:
https://docs.google.com/presentation/d/1kmgUwZJ1hp3s40V4uQsB9tE8HK-cYsbUvUTSsVErkMw/edit?usp=sharing

## Layout

| Folder | What it holds |
|---|---|
| `pangenome/bwt/` | the BWT of a collection: construction, the search index, genome similarity, read assignment |
| `pangenome/colored_debruijn/` | colored de Bruijn graph answering the same two questions, for comparison |
| `pangenome/scoring.py` | scoring either method: similarities against the true distances, read assignments against the true genome sets |
| `sequences/` | FASTA, collections on disk, read and query sampling, exact-match truth, the reference genome |
| `alfsim/` | simulated genome collections with [ALF](https://github.com/DessimozLab/ALF) (`alfsim/README.md`) |
| `realdata/` | real E. coli assemblies from NCBI (`realdata/README.md`) |
| `experiments/` | one script per measurement, results in `results/` |
| `tests/` | `python -m pytest` |
| `archive/` | kept as a record, not part of the current project: the first simulator, the midpoint scripts, and their results |

The BWT builders, the index and the de Bruijn graph are the project's own code (numpy + numba). Around them, Biopython reads FASTA, alignments and trees, scipy gives the Spearman correlation, pandas holds the experiments' tables, and matplotlib draws the figures. `conda env create -f environment.yml` installs everything.

## Data

```sh
python -m alfsim fetch-reference     # E. coli K-12 MG1655 -> data/reference/ (once)
python -m alfsim install             # ALF itself -> alf_tools/ (once)
python -m alfsim suite --small       # 100 kb collections -> data/alf_small/
python -m alfsim suite               # whole genome -> data/alf/
python -m alfsim samples --collection data/alf/d0.01   # reads and queries with ground truth
```

## The two questions

```sh
python -m pangenome.bwt.similarity   --collection data/alf/d0.01                  # genome against genome
python -m pangenome.bwt.assign_reads --collection data/alf/d0.01 --num-genomes 4  # read to its set of genomes
```

Every genome is indexed with its reverse complement, each sequence with its own terminator (so the BWT holds one `$` per sequence, as in ropebwt3); `--forward-only` gives the forward-strand index.

Each stage of the work stays runnable beside the ones that came after it:

| Part of `pangenome/bwt/` | Choices kept side by side | Option |
|---|---|---|
| `construction/` | nine ways to build the BWT | `--builder NAME` on `similarity` |
| `similarity/` | four ways to count runs: `sweep`, `parallel`, `naive`, `naive_parallel` | `--method NAME` on `similarity` |
| `index/` | six steps of the search index, from the baseline to a run-length encoded BWT | `--step NAME` on `assign_reads` |

`text.py` is how genomes become the indexed string.

The colored de Bruijn graph answers the same two questions from k-mers, also with both strands (`--forward-only` for the plain forward graph):

```sh
python -m pangenome.colored_debruijn.similarity   --collection data/alf/d0.01 --step packed
python -m pangenome.colored_debruijn.assign_reads --collection data/alf/d0.01 --num-genomes 4 --step packed
```

`--step dict` (the default) is a Python dictionary from each k-mer to its set of genomes; `--step packed` holds the same table in three numpy arrays. Both give the same results.

## Experiments

```sh
python -m experiments.accuracy_stress run          # both measures as genomes diverge
python -m experiments.read_assignment run          # read assignment accuracy, BWT against de Bruijn graph
python -m experiments.held_out_reads run           # reads from a genome that is not in the index
python -m experiments.bwt_construction run         # the nine builders side by side
python -m experiments.ropebwt3_comparison run --ropebwt3 PATH   # each index step against ropebwt3
python -m experiments.debruijn_colored run         # colored de Bruijn graph against the BWT
python -m experiments.bwt_similarity_scaling run   # cost of one sweep against one BWT per pair
python -m experiments.bwt_similarity_parallel run  # what extra cores buy
```

Each takes `plot` in place of `run` to redraw its figures from the saved tables. Shared pieces: `experiments/common.py` (tables, timing), `experiments/figures.py` (the look of every figure), `experiments/alf_data.py` (the genomes each experiment uses). Open follow-up work is in `TODO.md`.
