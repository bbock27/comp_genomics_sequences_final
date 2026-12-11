# Real genome collections

Turns a pinned random sample of complete E. coli genomes from NCBI into one clean chromosome each, with a consistent strand and start. Needs the `pangenome` environment.

## Quick start
Run from the repository root:

```sh
# once, by hand: the 50 assemblies (250 MB) with NCBI's datasets tool, unpacked into data/real/ecoli/raw
grep -v '^#' realdata/ecoli_accessions.tsv | tail -n +2 | cut -f1 > accessions.txt
datasets download genome accession --inputfile accessions.txt --include genome --filename ecoli.zip
unzip ecoli.zip -d data/real/ecoli/raw

python -m realdata   # clean and orient the assemblies -> genomes.fasta
```

This writes `data/real/ecoli/`:

| File | Contents |
|---|---|
| `genomes.fasta` | 50 chromosomes, records `g000` to `g049`, 248 million bases |
| `genomes.tsv` | per genome: accession, strain, length, and what preprocessing did |
| `manifest.json` | summary |
| `raw/` | the assemblies as downloaded |

## Format
`data/real/ecoli/` is a collection directory, read with `load_collection`:

- `genomes.fasta` has records `g000`, `g001`, ... and the first `n` records are the `n`-genome collection. Genomes are in random order, so that is a random subset.
- Reads are not stored: the experiments sample them in memory, from either strand, each with its source genome and every genome that contains its error-free original.

There is no true variant list or tree for real genomes.

## Which genomes
`realdata/ecoli_accessions.tsv` lists the 50 assemblies. It is tracked in git, so everyone gets the same genomes. They were drawn at random (seed 447) from the 5,511 complete RefSeq E. coli assemblies available on 2026-11-11, excluding ones NCBI flags as atypical.

## Preprocessing
1. **Chromosome only.** An assembly's FASTA holds the chromosome and any plasmids as separate records. The longest record is kept.
2. **No ambiguous bases.** Characters outside ACGT are removed. Genomes with more than 100 are skipped.
3. **Same strand and start.** Every chromosome is reverse-complemented if needed and rotated to begin at the first base of the dnaA gene, reading in dnaA's direction. dnaA is found by matching 31-mers of the K-12 dnaA sequence (`dnaA_k12.fasta`). Genomes where it cannot be found are skipped.

`genomes.tsv` records the result for each genome:

| Column | Meaning |
|---|---|
| `records`, `other_bases_dropped` | records in the assembly, and bases in the ones dropped (plasmids) |
| `ambiguous_removed` | non-ACGT characters removed |
| `strand` | `-` if the chromosome was reverse-complemented |
| `rotation` | bases moved from the front to the back |
| `anchor_votes` | dnaA 31-mers that agreed on the start |

## What this does not do
- **It does not make the genomes collinear.** Real genomes differ by inversions, insertions, and gene gain and loss. A shared start and strand only removes the arbitrary differences in how each was deposited.
- **There is no variant log or pairwise truth.** Ground truth for read placement comes from sampling reads (the `source_in` column). For genome comparison, the exact string-side answer has to serve as the reference.
- **Plasmids are discarded,** so plasmid-borne genes are not in the collection.
