# pangenome/


| File | What it is |
|---|---|
| `data.py` | FASTA, loading a collection and its true distances, sampling reads, scoring, tables and timing |
| `bwt.py` | the BWT index: SA-IS, run-length BWT, backward search, read voting, similarity from run counts |
| `debruijn.py` | the colored de Bruijn graph in dictionaries: nodes, colors, edges, read voting, shared k-mers |
| `tests.py` | `python -m pytest pangenome/tests.py` |

```sh
python pangenome/make_alf_genomes.py --small     # simulated collections -> data/alf_small/ (drop --small for 4.6 Mb)
python pangenome/prepare_real_genomes.py         # clean the downloaded E. coli assemblies -> data/real/ecoli/

python pangenome/similarity_accuracy.py          # both similarity measures as genomes diverge
python pangenome/similarity_cost.py              # ways to compute the BWT distance, and what cores buy
python pangenome/read_assignment.py              # read -> set of genomes, BWT against graph
python pangenome/held_out_reads.py               # reads of a genome that is not in the index
python pangenome/debruijn_k_sweep.py             # the graph alone: choosing k, growth
python pangenome/debruijn_memory.py              # time and peak memory of the graph at full size (28 GB)
python pangenome/real_genomes.py                 # both questions on 50 real genomes (graph part needs --graph and 28 GB)

python pangenome/versions/1_prefix_doubling.py      # how the string index was built, one script per version;
python pangenome/versions/2_sais.py                 # each holds its version's code, measures it and checks it
python pangenome/versions/3_insertion.py            # against bwt.py
python pangenome/versions/4_plain_index.py
python pangenome/versions/5_run_length_index.py
python pangenome/versions/ropebwt3_comparison.py PATH   # ropebwt3 on the same genomes and reads (PATH = its binary)
```

Each script writes its table and figures to `pangenome/results/<name>/`. `--plot` redraws figures from the saved table and `--full` uses the 4.6 Mb collections, where a script has them. On the 100 kb collections every script reproduces the tables under `results/` except for times and memory.

The dictionary graph costs about 850 bytes per k-mer: 16 genomes of 4.6 Mb need about 12 GB and the 50 real genomes 28 GB (`debruijn_memory.py` measures this).
