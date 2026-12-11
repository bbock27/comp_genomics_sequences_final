"""Real genome collections.

    python -m realdata

cleans the downloaded assemblies and writes genomes.fasta: chromosome only,
no ambiguous bases, same strand and start.

The assemblies listed in realdata/ecoli_accessions.tsv (tracked in git) have
to be in data/real/ecoli/raw, as NCBI's datasets tool unpacks them. The
download command is in realdata/README.md.
"""

import argparse
import json
import sys
from pathlib import Path

from pangenome.data.seq import sha256_of, write_fasta

from .preprocess import load_anchor, process_assembly

def log(message):
    print(message, file=sys.stderr, flush=True)


PACKAGE = Path(__file__).parent
NAME = "ecoli"       # the only dataset: realdata/ecoli_accessions.tsv -> data/real/ecoli
MAX_AMBIGUOUS = 100  # skip genomes with more non-ACGT characters
MIN_VOTES = 20       # skip genomes with fewer agreeing dnaA k-mers


def read_accessions():
    path = PACKAGE / f"{NAME}_accessions.tsv"
    if not path.exists():
        raise SystemExit(f"{path} not found")
    lines = [l.rstrip("\n").split("\t") for l in path.read_text().splitlines() if l and not l.startswith("#")]
    return [dict(zip(lines[0], row)) for row in lines[1:]]


# --------------------------------------------------------------------------

def cmd_preprocess(args):
    out = Path(args.data) / NAME
    rows = read_accessions()
    anchor = load_anchor()
    records, table, skipped = [], [], []
    for row in rows:
        acc = row["accession"]
        files = sorted((out / "raw" / "ncbi_dataset" / "data" / acc).glob("*.fna"))
        if not files:
            raise SystemExit(f"{acc} is not in {out / 'raw'}; see realdata/README.md for the download")
        p = process_assembly(files[0], anchor)
        status = "ok"
        if p.anchor_votes < MIN_VOTES:
            status = "skipped: dnaA not found"
        elif p.ambiguous > MAX_AMBIGUOUS:
            status = f"skipped: {p.ambiguous} ambiguous bases"
        if status == "ok":
            name = f"g{len(records):03d}"
            records.append((f"{name} {acc} strain={row['strain'] or '-'}", p.seq))
        else:
            name = "-"
            skipped.append(acc)
        table.append([name, acc, row["strain"] or "-", len(p.seq), p.records, p.other_bases, p.ambiguous, p.strand,
                      p.rotation, p.anchor_votes, status])
        log(f"  {name:5s}{acc}  {len(p.seq):>8} bp  strand {p.strand}  rotated {p.rotation:>8}  "
            f"plasmid records {p.records - 1}  ambiguous {p.ambiguous}  {'' if status == 'ok' else status}")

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
        "anchor_sha256": sha256_of(anchor),
        "note": "Genomes are in sampled (random) order, so the first n records are a random n-genome subset.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"wrote {out / 'genomes.fasta'}: {len(records)} genomes, {sum(len(s) for _, s in records)} bases"
        + (f"; skipped {len(skipped)}" if skipped else ""))
    return 0

def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m realdata", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/real", help="where the collection is")
    return cmd_preprocess(parser.parse_args(argv))
