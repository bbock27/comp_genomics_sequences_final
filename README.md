# comp_genomics_sequences_final

Pangenome indexing of near-identical genomes: which genomes are similar, and which genomes a read belongs to.

Mid-point check slides:
https://docs.google.com/presentation/d/1kmgUwZJ1hp3s40V4uQsB9tE8HK-cYsbUvUTSsVErkMw/edit?usp=sharing

## Layout

| Folder | What it holds |
|---|---|
| `pangenome/data/` | genomes, collections, reads and their ground truth, independent of any index |
| `pangenome/bwt/` | the BWT index: construction, search, read assignment, similarity from run counts |
| `pangenome/debruijn/` | the colored de Bruijn graph, answering the same two questions |
| `pangenome/scoring.py` | votes to assignments, and scoring either index: distances against a reference, read assignments against the true genome sets |
| `alfsim/` | simulated genome collections with [ALF](https://github.com/DessimozLab/ALF) (`alfsim/README.md`) |
| `realdata/` | real E. coli assemblies from NCBI (`realdata/README.md`) |
| `experiments/` | one script per measurement, results in `results/` |
| `tests/` | `python -m pytest`; `tree_genomes.py` makes their small collections with a known truth |

The BWT builders, the index and the de Bruijn graph are the project's own code (numpy + numba). Around them, Biopython reads FASTA, alignments and trees, scipy gives the Spearman correlation, pandas holds the experiments' tables, and matplotlib draws the figures. `conda env create -f environment.yml` installs everything; everything runs from the repository root. `docs/codebase_diagram.svg` is a map of the code.

## Data

```sh
mkdir -p data/reference alf_tools
curl -L "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000913.3&rettype=fasta&retmode=text" \
     -o data/reference/ecoli_k12_mg1655.fasta                                   # E. coli K-12 MG1655, 4,641,652 bp (once)
curl -L https://github.com/DessimozLab/ALF/releases/download/0.99/ALF_standalone.tar.gz | tar -xz -C alf_tools   # ALF 0.99 (once, 5 MB)
python -m alfsim --small       # 100 kb collections -> data/alf_small/
python -m alfsim               # whole genome -> data/alf/
```

## The two questions

Which genomes does a read belong to, and how similar are two genomes. The two indexes are two classes with the same methods, and the experiments call them directly; there is no command line.

```python
from pangenome.data.collection import load_collection
from pangenome.bwt import RunLengthBwtIndex
from pangenome.debruijn.index import DebruijnIndex
genomes = load_collection("data/alf_small/d0.01")
index = RunLengthBwtIndex.build(genomes)   # or DebruijnIndex.build(genomes)
index.assign(reads)                        # for each read, the genomes it belongs to
index.distances()                          # a matrix: 0 for identical genomes, about 1 for unrelated ones
```

Every genome is indexed with its reverse complement unless `both_strands=False` is passed to `build`.

### The BWT index (`pangenome/bwt/`)

Each sequence has its own terminator, so the BWT holds one `$` per sequence, as in ropebwt3. Each stage of the work stays runnable beside the ones that came after it:

| Part | Choices kept side by side | Option |
|---|---|---|
| `construction/` | three ways to build the BWT: two suffix sorters and one that inserts | `builder=` of `build` and of the similarity methods |
| `fm_index.py` | two ways to count runs for similarity, `sweep` and `naive`, each on one core or several | `BwtIndex.similarity_sweep`, `BwtIndex.similarity_naive`, `workers=` |
| `fm_index.py` | the two versions of the search index, subclasses of `BwtIndex`: `PlainBwtIndex` (baseline) and `RunLengthBwtIndex` | the class you build |

`BwtIndex` does everything but keep the BWT; each subclass says how the BWT is kept and how rank reads it (the numba code is in `stores.py`). Every array is as narrow as the collection allows. Any builder function works with either class, for example `RunLengthBwtIndex.build(genomes, builder=bwt_insertion)`, and `BwtIndex.load(path)` gives back the class that was saved. `text.py` is how genomes become the indexed string, and the backward search, read voting and similarity are all in `fm_index.py` with the class.

### The colored de Bruijn graph (`pangenome/debruijn/`)

The graph is kept in Python dictionaries: each k-mer with its set of genomes and its edges, a k-mer and its reverse complement being one node (`graph.py`). It is simple, slow and large: 16 genomes of 4.6 Mb take about two minutes and 8 GB (about 570 bytes per k-mer), and the 50 real genomes do not fit in 16 GB.

## Experiments

```sh
python -m experiments.similarity_accuracy      # both similarity measures as genomes diverge
python -m experiments.similarity_cost          # time and memory of each way to compute similarity; what cores buy
python -m experiments.read_assignment          # read assignment accuracy, BWT against de Bruijn graph
python -m experiments.held_out_reads           # reads from a genome that is not in the index
python -m experiments.real_genomes             # both questions on 50 real E. coli genomes (reference: skani)
python -m experiments.bwt_construction         # the three builders side by side
python -m experiments.index_steps PATH         # each step of the BWT index against ropebwt3 (PATH = its binary)
python -m experiments.debruijn_graph           # the graph by itself: choosing k, growth
```

Each is one plain script that writes a table and its figures to `results/<name>/`; the top of each file says what it measures. `--plot`, where there is one, only redraws the figures from the saved table. `--full`, where there is one, runs the 4.6 Mb collections instead of the 100 kb ones and keeps the other rows of the table. `experiments/helpers.py` holds what several scripts need: building the two indexes, sampling reads, the two read experiments, tables and timing.
