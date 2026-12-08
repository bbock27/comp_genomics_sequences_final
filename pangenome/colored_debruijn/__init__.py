"""Colored de Bruijn graph of a collection, and the two questions asked of it.

graph         what the graph is: every k-mer of the forward strands with the
              genomes that contain it, and the edges between k-mers
canonical     step "dict": the colors with both strands, a k-mer and its
              reverse complement stored once
packed        step "packed": the same table in three numpy arrays
similarity    genome against genome: similarity from shared k-mers
assign_reads  read against collection: the genomes a read belongs to

    python -m pangenome.colored_debruijn.similarity   --collection data/alf_small/d0.01 [--step NAME]
    python -m pangenome.colored_debruijn.assign_reads --collection data/alf_small/d0.01 [--step NAME]

The steps give the same answers and differ in time and memory.
"""

STEPS = {
    "dict": "a Python dictionary from each k-mer to its set of genomes",
    "packed": "sorted 64-bit k-mers with a color number each (numpy + numba)",
}
DEFAULT_K = 31


def table_class(step: str):
    """The color table class of one step (imported on demand)."""
    if step == "dict":
        from .canonical import ColorTable
        return ColorTable
    if step == "packed":
        from .packed import PackedColorTable
        return PackedColorTable
    raise ValueError(f"unknown step {step}; choose from {', '.join(STEPS)}")
