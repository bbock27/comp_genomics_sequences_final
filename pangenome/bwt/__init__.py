"""The BWT of a genome collection and the two questions asked of it.

Layers, each using only the ones above it:

text           how genomes become the indexed string: terminators, both
               strands, and the two arrays every builder returns (BWT and
               document array)
construction   nine ways to build those arrays, behind one registry
index          the index for searching, as a series of steps from the
               baseline to a run-length encoded BWT
similarity     genome against genome: distance from BWT run counts
assign_reads   read against collection: the genomes a read belongs to

Commands:
    python -m pangenome.bwt.similarity     --collection DIR [--method NAME] [--builder NAME]
    python -m pangenome.bwt.assign_reads   --collection DIR [--step NAME]

Every earlier way of doing a step stays runnable through those options.
"""
