"""Clean and orient the downloaded E. coli assemblies into one collection.

    python pangenome/prepare_real_genomes.py

For every assembly: keep the longest record, remove
characters outside ACGT, and reverse-complement and rotate the chromosome so
that it starts at the first base of dnaA, found with 31-mers of the K-12
dnaA gene (pangenome/dnaA_k12.fasta). A genome with more than 100 removed
characters, or where dnaA is not found, is skipped.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from data import clean, genome_name, packed_kmers, read_fasta, revcomp, write_fasta

HERE = Path(__file__).resolve().parent  # the accession list and the anchor are kept beside this script
ACCESSIONS = HERE / "ecoli_accessions.tsv"
ANCHOR_FILE = HERE / "dnaA_k12.fasta"
NAME = "ecoli"       # the collection is written to data/real/ecoli
K = 31               # length of the dnaA k-mers
MAX_AMBIGUOUS = 100  # skip genomes with more non-ACGT characters
MIN_VOTES = 20       # skip genomes with fewer agreeing dnaA k-mers


def log(message):
    print(message, file=sys.stderr, flush=True)


# The rows of the accession list, as dictionaries (accession, strain, ...).
def read_accessions():
    if not ACCESSIONS.exists():
        raise SystemExit(f"{ACCESSIONS} not found")
    lines = [l.rstrip("\n").split("\t") for l in ACCESSIONS.read_text().splitlines() if l and not l.startswith("#")]
    return [dict(zip(lines[0], row)) for row in lines[1:]]


# The K-12 dnaA gene, the sequence every chromosome is made to start with.
def load_anchor():
    return read_fasta(ANCHOR_FILE)[0][1]


# Where a copy of the anchor starts in the genome, by k-mer voting: each anchor k-mer found votes
# for (its position - its offset in the anchor). Returns (start modulo genome length, number of
# agreeing k-mers), or (-1, 0) if no anchor k-mer is in the genome.
def anchor_start(genome_kmers, anchor, genome_length):
    akm = packed_kmers(anchor, K)
    values, first = np.unique(akm, return_index=True)  # ignore k-mers repeated within the anchor
    hits = np.nonzero(np.isin(genome_kmers, values))[0]
    if len(hits) == 0:
        return -1, 0
    offsets = first[np.searchsorted(values, genome_kmers[hits])]
    starts = (hits - offsets) % genome_length
    mode, count = Counter(starts.tolist()).most_common(1)[0]
    # hits within 60 bases of the most common start belong to the same gene copy
    delta = (starts - mode + genome_length // 2) % genome_length - genome_length // 2
    near = np.abs(delta) <= 60
    best = np.argmin(np.where(near, offsets, len(anchor)))
    return int(starts[best]), int(near.sum())


# Reverse-complement and rotate a circular chromosome to start at the anchor. Returns (sequence,
# strand, rotation, votes): strand is '-' if it was reverse-complemented, rotation the bases moved
# from the front to the back (after any flip), votes the anchor k-mers that agree on the start.
# With 0 votes the sequence is returned unchanged.
def normalize(seq, anchor):
    n = len(seq)
    kmers = packed_kmers(seq, K)
    fwd_start, fwd_votes = anchor_start(kmers, anchor, n)
    rc_votes = anchor_start(kmers, revcomp(anchor), n)[1]
    if max(fwd_votes, rc_votes) == 0:
        return seq, "+", 0, 0
    if fwd_votes >= rc_votes:
        strand, start, votes = "+", fwd_start, fwd_votes
    else:
        # flip the genome, then find the start again on the forward strand
        seq, strand = revcomp(seq), "-"
        start, votes = anchor_start(packed_kmers(seq, K), anchor, n)
    return seq[start:] + seq[:start], strand, start, votes


# One assembly file to one clean, oriented chromosome. Returns a dictionary with seq (the
# chromosome), records (records in the assembly), other_bases (bases in the records that were
# dropped), ambiguous (non-ACGT characters removed), and strand, rotation, anchor_votes as
# normalize returns them.
def process_assembly(fasta, anchor):
    records = read_fasta(fasta)
    if not records:
        raise ValueError(f"{fasta}: no FASTA records")
    raw = records[0][1]
    for _, candidate in records[1:]:  # keep the longest record (the first one on a tie)
        if len(candidate) > len(raw):
            raw = candidate
    seq, dropped = clean(raw)
    seq, strand, rotation, votes = normalize(seq, anchor)
    return {"seq": seq, "records": len(records), "other_bases": sum(len(s) for _, s in records) - len(raw),
            "ambiguous": dropped, "strand": strand, "rotation": rotation, "anchor_votes": votes}


# Process every assembly of the accession list and write the collection.
def prepare(data_folder):
    out = Path(data_folder) / NAME
    anchor = load_anchor()
    records, table, skipped = [], [], []
    for row in read_accessions():
        acc = row["accession"]
        files = sorted((out / "raw" / "ncbi_dataset" / "data" / acc).glob("*.fna"))
        if not files:
            raise SystemExit(f"{acc} is not in {out / 'raw'}; the download commands are at the top of this file")
        p = process_assembly(files[0], anchor)
        status = "ok"
        if p["anchor_votes"] < MIN_VOTES:
            status = "skipped: dnaA not found"
        elif p["ambiguous"] > MAX_AMBIGUOUS:
            status = f"skipped: {p['ambiguous']} ambiguous bases"
        if status == "ok":
            name = genome_name(len(records))
            records.append((f"{name} {acc} strain={row['strain'] or '-'}", p["seq"]))
        else:
            name = "-"
            skipped.append(acc)
        table.append([name, acc, row["strain"] or "-", len(p["seq"]), p["records"], p["other_bases"], p["ambiguous"],
                      p["strand"], p["rotation"], p["anchor_votes"], status])
        log(f"  {name:5s}{acc}  {len(p['seq']):>8} bp  strand {p['strand']}  rotated {p['rotation']:>8}  "
            f"plasmid records {p['records'] - 1}  ambiguous {p['ambiguous']}  {'' if status == 'ok' else status}")

    write_fasta(out / "genomes.fasta", records)
    cols = ["genome", "accession", "strain", "length", "records", "other_bases_dropped", "ambiguous_removed", "strand",
            "rotation", "anchor_votes", "status"]
    with open(out / "genomes.tsv", "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in table:
            fh.write("\t".join(map(str, r)) + "\n")
    manifest = {
        "kind": "real", "name": NAME, "genomes": len(records), "skipped": skipped,
        "genome_lengths": [len(s) for _, s in records],
        "preprocessing": "longest record only; non-ACGT removed; reverse-complemented and rotated to start at dnaA",
        "anchor_sha256": hashlib.sha256(anchor.encode()).hexdigest(),
        "note": "Genomes are in sampled (random) order, so the first n records are a random n-genome subset.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"wrote {out / 'genomes.fasta'}: {len(records)} genomes, {sum(len(s) for _, s in records)} bases"
        + (f"; skipped {len(skipped)}" if skipped else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean and orient the downloaded E. coli assemblies.")
    parser.add_argument("--data", default="data/real", help="folder that holds ecoli/raw (default data/real)")
    prepare(parser.parse_args().data)
