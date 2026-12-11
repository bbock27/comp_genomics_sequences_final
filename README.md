# comp_genomics_sequences_final

Pangenome indexing of near-identical genomes with two indexes, a BWT index and a colored de Bruijn graph, asked the same two questions: which genomes a read belongs to, and how similar two genomes are.

Mid-point check slides:
https://docs.google.com/presentation/d/1kmgUwZJ1hp3s40V4uQsB9tE8HK-cYsbUvUTSsVErkMw/edit?usp=sharing

## Layout

All code is in `pangenome/`: three shared files of plain functions and one script per result. `pangenome/README.md` lists every script.

| Path | What it holds |
|---|---|
| `pangenome/data.py` | FASTA, loading a collection and its true distances, sampling reads, scoring, tables and timing |
| `pangenome/bwt.py` | the BWT index: SA-IS, run-length BWT, backward search, read voting, similarity from run counts |
| `pangenome/debruijn.py` | the colored de Bruijn graph in dictionaries, answering the same two questions |
| `pangenome/*.py` | one script per experiment, and two that prepare the data |
| `pangenome/versions/` | how the BWT index was built, one self-contained script per version |
| `pangenome/tests.py` | the two indexes against brute-force answers |
| `results/`, `pangenome/results/` | tables and figures |
| `writeup/` | the report |

The indexes are the project's own code (numpy + numba). Biopython reads FASTA, alignments and trees, scipy gives the Spearman correlation, pandas holds the tables, and matplotlib draws the figures. `conda env create -f environment.yml` installs everything. Everything runs from the repository root.

## Data

```sh
mkdir -p data/reference alf_tools
curl -L "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000913.3&rettype=fasta&retmode=text" \
     -o data/reference/ecoli_k12_mg1655.fasta                                   # E. coli K-12 MG1655, 4,641,652 bp (once)
curl -L https://github.com/DessimozLab/ALF/releases/download/0.99/ALF_standalone.tar.gz | tar -xz -C alf_tools   # ALF 0.99 (once, 5 MB)
python pangenome/make_alf_genomes.py --small    # 100 kb collections -> data/alf_small/ (15 s)
python pangenome/make_alf_genomes.py            # whole genome -> data/alf/ (5 minutes per divergence)
```

Simulated genomes come from [ALF](https://github.com/DessimozLab/ALF), whose output is read as ALF writes it. ALF ships binaries for Linux x86-64 and macOS x86-64; on Apple silicon the macOS one runs through Rosetta. The 50 real E. coli genomes are downloaded from NCBI and cleaned by `pangenome/prepare_real_genomes.py`; the commands are at the top of that file. `data/` and `alf_tools/` are git-ignored.

## The two questions

```python
import sys; sys.path.insert(0, "pangenome")
import bwt, debruijn
from data import load_collection

genomes = load_collection("data/alf_small/d0.01")
index = bwt.build_index(genomes)           # or graph = debruijn.build_graph(genomes)
bwt.assign(index, reads)                   # for each read, the genomes it belongs to
bwt.distances(index)                       # a matrix: 0 for identical genomes, about 1 for unrelated ones
```

Every genome is indexed with its reverse complement unless `both_strands=False` is passed.

The de Bruijn graph is simple, slow and large: about 570 bytes per k-mer, so 16 genomes of 4.6 Mb take about two minutes and 8 GB, and the 50 real genomes do not fit in 16 GB.

## Running

```sh
python -m pytest pangenome/tests.py
python pangenome/read_assignment.py             # any script; see pangenome/README.md for the list
```

Each script writes its table and figures to `pangenome/results/<name>/`. `--plot` redraws figures from the saved table, and `--full` uses the 4.6 Mb collections, where a script has them.
