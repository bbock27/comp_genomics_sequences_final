"""OLD: the project's first, in-house simulator of genome collections.

Genome collections are now simulated with ALF (see alfsim). This package is
kept runnable as the record of the earlier experiments (the midpoint
presentation and the results in archive/results),
and its output goes to data/old_synthetic and data/old_synthetic_small.

Nothing in the current project depends on it. What was not specific to this
simulator (FASTA reading, collection loading, read and query sampling,
exact-match truth, the reference download, the random control) lives in the
sequences package, and this package uses it from there.

Modules
-------
genomes  mutate a reference into near-identical copies, with a variant log
reads    the shared read sampler, plus reference coordinates from the log
queries  the shared query patterns, plus recombinants built from the log
cli      command-line entry point (python -m archive.old_simulator ...)
"""

__version__ = "0.1.0"
