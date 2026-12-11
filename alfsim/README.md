# Genome simulation with ALF

Simulated genome collections come from **ALF**, the Artificial Life Framework ([Dalquen et al., *Mol. Biol. Evol.* 2012](https://doi.org/10.1093/molbev/msr268), [github.com/DessimozLab/ALF](https://github.com/DessimozLab/ALF)). ALF evolves a root genome along a species tree with a real substitution model and indels.

This package prepares ALF's input, runs it, and reads the result. **ALF's output is left exactly as ALF writes it**; the tools read it directly (see [Using a run](#using-a-run)).

## Quick start
Run from the repository root:

```sh
mkdir -p data/reference alf_tools
curl -L "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000913.3&rettype=fasta&retmode=text" \
     -o data/reference/ecoli_k12_mg1655.fasta                                   # E. coli K-12 MG1655, 4,641,652 bp (once)
curl -L https://github.com/DessimozLab/ALF/releases/download/0.99/ALF_standalone.tar.gz | tar -xz -C alf_tools   # ALF 0.99 (once, 5 MB)
python -m alfsim --small        # first 100 kb, 16 genomes x 2 divergences -> data/alf_small/ (15 s)
python -m alfsim                # whole genome -> data/alf/ (5 minutes per divergence)
python -m pytest
```

`alf_tools/` and `data/` are git-ignored. The same command gives byte-identical genomes.

**Platforms.** ALF ships its interpreter (Darwin) for Linux x86-64 and macOS x86-64 only. On Apple silicon the macOS binary runs through Rosetta. ALF's own `bin/alfsim` launcher refuses arm64, so this package calls the interpreter directly, with the larger stack limit the launcher would set.

## What a run writes

```
data/alf/d0.01/
  root_loci.fasta      the reference cut into loci (ALF's root genome, as FASTA)
  root.db              the same loci as a Darwin database, which is what ALF reads
  alf-params.drw       the ALF parameter file for this run
  run.json             parameters, seed, ALF version, reference checksum
  alf.log              ALF's console output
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
- **The alignments are the ground truth.** There is no variant list relative to the reference and no pairwise-distance table; true pairwise distances are counted on the alignments.

## Using a run
`load_collection` accepts the run directory (`data/alf/d0.01`, or `data/alf/d0.01/alf`).

- **Genomes.** Genome `g000` is species `SE001`, `g001` is `SE002`, and so on. Each genome is its locus records joined in file order. `num_genomes=N` takes the first `N` species.
- **True distance for genome similarity.** The experiments score against the realised distance on ALF's true alignments: columns where the two genomes differ (a mismatch, or a base against a gap) divided by columns where either has a base.
- **Reads.** The experiments sample reads in memory (`pangenome/data/reads.py`), cut from either strand. Each read comes with its source genome and all the genomes that contain its error-free original on either strand, from exact search.

From Python:

```python
from pangenome.data.collection import load_collection
from pangenome.data.alf_run import find_run, true_distances
genomes = load_collection("data/alf/d0.01", num_genomes=4)
truth = true_distances(find_run("data/alf/d0.01"), 4)
```

## The model
The model is fixed (it is the parameter template at the top of `cli.py`); a collection is set by the reference length, the number of genomes, the divergence and the seed.

- **Root genome.** The reference (non-ACGT characters dropped) is cut into consecutive loci of 5000 bases. ALF's unit is an ordered set of sequences.
- **Tree.** A random birth-death tree with one leaf per genome (16), scaled so the deepest leaf is the divergence, in substitutions per site, from the root. Branch lengths are perturbed so leaves sit at different depths.
- **Substitutions.** HKY, transitions at twice the rate of transversions, base frequencies taken from the reference.
- **Indels.** Insertions and deletions each occur at 0.125 per substitution, so roughly 80% of events are substitutions, 10% insertions, 10% deletions. Lengths are geometric with mean 2, capped at 10.
- **Locus-level events** (duplication, loss, lateral transfer, inversion, translocation) are off.

Checked on the small suite: the realized mismatch rate between two genomes in the true alignments matches their distance in `RealTree.nwk` (for example 0.0138 against 0.0137).

## Commands

```sh
python -m alfsim --divergence 0.001 0.01 0.05      # 16 genomes of the whole reference, seed 0
```

For any other size, call the function the command uses:

```python
from alfsim.cli import make_genomes
make_genomes(200_000, 8, 0.005, 447, "data/alf_custom")   # reference bases, genomes, divergence, seed, output
```

A run refuses to write into a directory that already has an `alf/` folder.

## Timing
On an Apple M-series laptop (through Rosetta), 16 genomes: 100 kb takes 7 s, 500 kb takes 35 s, the whole 4.6 Mb genome takes 5 minutes and 235 MB.
