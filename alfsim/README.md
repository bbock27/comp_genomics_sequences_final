# Genome simulation with ALF

Simulated genome collections now come from **ALF**, the Artificial Life Framework ([Dalquen et al., *Mol. Biol. Evol.* 2012](https://doi.org/10.1093/molbev/msr268), [github.com/DessimozLab/ALF](https://github.com/DessimozLab/ALF)). ALF evolves a root genome along a species tree with a real substitution model, indels, and optional locus-level events (duplication, loss, lateral transfer, inversion, translocation).

This package prepares ALF's input, runs it, and reads the result. **ALF's output is left exactly as ALF writes it**; the similarity tools and the read sampler read it directly (see [Using a run](#using-a-run)). The old simulator in `old_simulator/` still works. Moving the experiment scripts to ALF data is tracked in [`TODO.md`](../TODO.md).

## Quick start
Run from the repository root:

```sh
python -m alfsim fetch-reference          # E. coli K-12 MG1655 -> data/reference/ (once)
python -m alfsim install              # ALF 0.99 stand-alone release -> alf_tools/ (once, 5 MB)
python -m alfsim suite --small        # first 100 kb, 16 genomes x 2 divergences -> data/alf_small/ (15 s)
python -m alfsim suite                # whole genome -> data/alf/ (5 minutes per divergence)
python -m alfsim samples --collection data/alf/d0.01    # reads and queries -> data/alf/d0.01/n001 ... n016
python -m pangenome.bwt.similarity --collection data/alf/d0.01
python -m pytest
```

`alf_tools/` and `data/` are git-ignored. The same command with the same `--seed` gives byte-identical genomes.

**Platforms.** ALF ships its interpreter (Darwin) for Linux x86-64 and macOS x86-64 only. On Apple silicon the macOS binary runs through Rosetta. ALF's own `bin/alfsim` launcher refuses arm64, so this package calls the interpreter directly, with the larger stack limit the launcher would set.

## What a run writes

```
data/alf/d0.01/
  root_loci.fasta      the reference cut into loci (ALF's root genome, as FASTA)
  root.db              the same loci as a Darwin database, which is what ALF reads
  alf-params.drw       the ALF parameter file for this run
  run.json             parameters, seed, ALF version and checksum, reference checksum
  alf.log              ALF's console output
  n001/ ... n016/      reads and queries, after 'python -m alfsim samples'
  samples.json         how they were sampled
  alf/                 ALF's output, untouched
    DB/SE001_dna.fa ... SE016_dna.fa   one file per genome, one record per locus
    MSA/MSA_<locus>_dna.fa             true alignment of each locus across the genomes
    RealTree.nwk                       the true species tree
    logfile.txt                        every indel and locus-level event, with its time
    used_alf-params.drw                ALF's copy of the parameter file
```

Things to know about ALF's files:

- **Genomes are split by locus.** `SE001_dna.fa` has records `G1_SE001, sequence type: dna, locus: 1`, `G2_SE001, ...`. With no locus-level events, joining a genome's records in order gives one continuous chromosome. (`SE###_aa.fa` files are also written; they are meaningless for nucleotide runs.)
- **Species are numbered from 1**: `SE001` ... `SE016` in the FASTA names, `S001/00012` (species/locus entry) in the alignments.
- **`RealTree.nwk` is in PAM units.** Divide branch lengths by 100 to get substitutions per site.
- **The alignments are the ground truth.** There is no variant list relative to the reference and no pairwise-distance table. True pairwise distances come from the tree (expected) or from the alignments (realized).

## Using a run
Every tool that takes `--collection` accepts the run directory (`data/alf/d0.01`, or `data/alf/d0.01/alf`):

```sh
python -m pangenome.bwt.similarity --collection data/alf/d0.01
python -m pangenome.colored_debruijn.similarity --collection data/alf/d0.01 --num-genomes 8
python -m alfsim samples --collection data/alf/d0.01 --num-reads 5000
```

- **Genomes.** Genome `g000` is species `SE001`, `g001` is `SE002`, and so on. Each genome is its locus records joined in file order. `--num-genomes N` takes the first `N` species.
- **True distance for genome similarity.** The tools score against the realised distance on ALF's true alignments: columns where the two genomes differ (a mismatch, or a base against a gap) divided by columns where either has a base. If a run has no `MSA/`, the path length in `RealTree.nwk` is used instead. The tool prints which one it used. With locus-level events on, a locus counts for a pair only when both genomes have exactly one copy of it.
- **Reads and queries.** `python -m alfsim samples` writes reads and query patterns for each collection size (`archive/old_simulator/README.md` describes the columns), with `present_in` and `source_in` from exact search of the genomes. `ref_offset` is `-1` and there are no recombinant queries, because an ALF run has no reference coordinates.

From Python:

```python
from sequences.collection import load_collection
from alfsim.ingest import find_run, true_distances
genomes = load_collection("data/alf/d0.01", num_genomes=4).genomes
truth, kind = true_distances(find_run("data/alf/d0.01"), 4)     # kind: "alignment" or "tree"
```

## The model
- **Root genome.** The reference (non-ACGT characters dropped) is cut into consecutive loci of `--locus-length` bases (default 5000). ALF's unit is an ordered set of sequences, and locus-level events move whole loci.
- **Tree.** A random birth-death tree with `--species` leaves (default 16), scaled so the deepest leaf is `--divergence` substitutions per site from the root. Branch lengths are perturbed so leaves sit at different depths (`--ultrametric` turns that off). `--tree file.nwk` uses your own tree instead, with branch lengths in substitutions per site.
- **Substitutions.** HKY, transitions at twice the rate of transversions, base frequencies taken from the reference. `--subst-model` (`HKY`, `F84`, `TN93`, `GTR`) and `--subst-params` change it.
- **Indels.** Insertions and deletions each occur at `--indel-rate` (default 0.125) per substitution, so roughly 80% of events are substitutions, 10% insertions, 10% deletions, like the old simulator. Lengths are geometric with mean 2, capped at 10 (`--indel-model`, `--indel-params`, `--max-indel`).
- **Locus-level events** are off by default. `--duplication-rate`, `--loss-rate`, `--lgt-rate`, `--inversion-rate`, and `--translocation-rate` turn them on; each is a rate per locus per substitution per site of tree distance.

Checked on the small suite: the realized mismatch rate between two genomes in the true alignments matches their distance in `RealTree.nwk` (for example 0.0138 against 0.0137).

## Commands

```sh
python -m alfsim genomes --divergence 0.005 --species 8 --out data/alf_custom
python -m alfsim genomes --tree my_tree.nwk --out data/alf_tree
python -m alfsim genomes --loss-rate 0.5 --duplication-rate 0.5 --inversion-rate 0.5 --out data/alf_events
python -m alfsim suite --divergence 0.001 0.01 0.05
```

A run refuses to write into a directory that already has an `alf/` folder. Run any command with `-h` for all options. `--outputs` passes other ALF `simOutput` values (`GeneTrees`, `Ancestral`, `DarwinDB`); `VP` needs GNU tar and fails to pack on macOS.

## Timing
On an Apple M-series laptop (through Rosetta), 16 genomes: 100 kb takes 7 s, 500 kb takes 35 s, the whole 4.6 Mb genome takes 5 minutes and 235 MB.

## What ALF does not provide
- **An unrelated control.** The experiments use uniformly random genomes (`sequences.seq.random_genomes`).
- **Nested collections.** The old simulator guaranteed that the first `n` genomes were the `n`-genome collection of the same model. An ALF run is one tree with a fixed number of leaves; a subset of its genomes is a valid collection but is not the same as a separate `n`-species run.
- **Reference coordinates and variant lists.** So no `ref_offset` for reads and no recombinant queries.
