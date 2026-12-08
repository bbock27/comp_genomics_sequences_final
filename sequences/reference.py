"""The reference genome every simulation starts from: E. coli K-12 MG1655."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

from .seq import clean, read_fasta, sha256_of

ECOLI_ACCESSION = "NC_000913.3"
ECOLI_LENGTH = 4_641_652
DEFAULT_REFERENCE = "data/reference/ecoli_k12_mg1655.fasta"


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def load_reference(path: str, start: int = 0, length: int | None = None) -> tuple[str, str]:
    """Load the first FASTA record, optionally only [start, start + length)."""
    if not Path(path).exists():
        raise SystemExit(f"{path} not found; run: python -m alfsim fetch-reference")
    records = read_fasta(path)
    if not records:
        raise SystemExit(f"{path}: no FASTA records")
    if len(records) > 1:
        log(f"warning: {path} has {len(records)} records; using only the first ({records[0][0]})")
    header, raw = records[0]
    seq, dropped = clean(raw)
    if dropped:
        log(f"warning: dropped {dropped} non-ACGT characters from the reference")
    if start or length is not None:
        end = len(seq) if length is None else start + length
        if not 0 <= start < end <= len(seq):
            raise SystemExit(f"region {start}..{end} is outside the reference (length {len(seq)})")
        seq, header = seq[start:end], f"{header} [region {start}..{end}]"
    return header, seq


def fetch_reference(out: str | Path = DEFAULT_REFERENCE, accession: str = ECOLI_ACCESSION, force: bool = False) -> None:
    """Download a FASTA record from NCBI (by default the E. coli reference)."""
    out = Path(out)
    if out.exists() and not force:
        log(f"{out} already exists (use --force to download again)")
        return
    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=nuccore&id={accession}&rettype=fasta&retmode=text"
    )
    log(f"downloading {accession} from NCBI ...")
    req = urllib.request.Request(url, headers={"User-Agent": "pangenome-simulator"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        text = resp.read().decode()
    if not text.startswith(">"):
        raise SystemExit("NCBI did not return FASTA; try again later")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    _, seq = load_reference(str(out))
    if accession == ECOLI_ACCESSION and len(seq) != ECOLI_LENGTH:
        raise SystemExit(f"unexpected length {len(seq)} (expected {ECOLI_LENGTH}); file kept at {out}")
    log(f"wrote {out} ({len(seq)} bp, sha256 {sha256_of(seq)[:16]}...)")
