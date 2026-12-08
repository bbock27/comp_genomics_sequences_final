# Task log

## ALF data in the downstream code and experiments

Genome simulation moved from `archive/old_simulator/` to ALF (`python -m alfsim`, see `alfsim/README.md`). ALF's output is kept exactly as ALF writes it; the downstream code reads it directly (`alfsim/ingest.py`). Items 1 to 4 below are done; what is left is the full-size runs on the compute server.

### Done: 1. Genome loading
`sequences.collection.load_collection` reads an ALF run as well as the old layout, so every tool that takes `--collection` accepts `data/alf/d0.01` (or its `alf/` directory): the BWT similarity tools, the de Bruijn similarity tool, and `python -m old_simulator reads` / `queries`.
- Decided: a genome is its locus records joined in file order, one chromosome string per genome. Still open if locus-level events are turned on: joined genomes then differ in locus content and order, which the indexes handle, but nothing downstream knows where the locus boundaries are.
- Decided: result files keep `g000`, `g001`, ... Genome `g00i` is ALF species `SE00(i+1)`.

### Done: 2. Ground truth for Q1
`load_truth` (`sequences/collection.py`) and `evaluate` (`pangenome/scoring.py`) take the collection directory and use `pairwise.tsv` when it exists and the ALF run otherwise. The summary line of each tool says which truth was used.
- Decided: for ALF the default truth is the realised distance on the true alignments: columns where the two genomes differ (mismatch, or a base against a gap) over columns where either has a base. The species tree (`RealTree.nwk`, PAM divided by 100) is the fallback when a run has no `MSA/` or a pair has no usable locus, and is available as `alfsim.ingest.true_distances(run, d, "tree")`.
- Note: this counts every inserted or deleted base, while the old simulator's `pairwise.tsv` counted each indel once. The two truths rank pairs the same way but are not on the same scale.
- With duplication, loss, or transfer on, a locus counts for a pair only if both genomes have exactly one copy.

### Done: 3. Reads and query patterns
`python -m alfsim samples --collection data/alf/d0.01` writes `n001/ ... n016/` next to the run's `alf/` directory, in the same files and columns as the old suite and `python -m realdata samples`. `present_in` and `source_in` come from exact search of the genomes, as before.
- Not done, and not needed for Q1 or Q2: `ref_offset` is `-1` and there are no recombinant queries, because an ALF run has no reference coordinates or variant list. Both would need a coordinate map built from the alignments.

### Done: 4. Experiments on ALF data
`experiments/alf_data.py` makes and caches the ALF collections the sweeps need (under `data/alf_experiments/`). These scripts now use ALF genomes, both-strand BWTs, and `load_truth`, and write to new folders so the earlier results stay:

| Script | New results folder | Earlier results (old simulator, forward strand) |
|---|---|---|
| `experiments/accuracy_stress.py` | `results/accuracy_stress_alf/` | `archive/results/accuracy_stress_old_simulator/` |
| `experiments/bwt_similarity_scaling.py` | `results/bwt_similarity_scaling_alf/` | `archive/results/bwt_similarity_scaling_old_simulator/` |
| `experiments/debruijn_colored.py` | `results/debruijn_colored_alf/` | `archive/results/debruijn_colored_old_simulator/` |
| `experiments/bwt_similarity_parallel.py` | `results/bwt_similarity_parallel_comparison/alf_*` | `.../old_synthetic_*` |
| `experiments/read_assignment.py` (new) | `results/read_assignment/` | none |

- Cost sweeps: each point is its own ALF run (a random tree), not the old star model, so pairs in a collection are no longer all equally distant. "identical" is copies of the reference; "unrelated" is still the old simulator's random control.
- **Still to run on the compute server** (full-size, too big for the laptop): `python -m experiments.debruijn_colored full` and `python -m experiments.bwt_similarity_parallel run` on `data/alf/d0.01`.
- **Not converted, on purpose:** `archive/midpoint/midpoint_figures.py` and `midpoint_figures_all_methods.py` are kept as the record of the midpoint presentation (old simulator, forward strand).

### 5. Things ALF has no counterpart for
- The unrelated random control (`old_simulator control`) stays with the old simulator.
- The star model (all pairs equally distant) would need a custom star tree passed with `--tree`.

### 6. Experiment helpers that read `pairwise.tsv` themselves
- Done for `experiments/debruijn_colored.py`. `true_matrix()` in `archive/midpoint/midpoint_figures.py` still parses `pairwise.tsv`, with the rest of that script.

## Open: after the both-strand index and read assignment

The BWT tools now index every genome with its reverse complement by default, and `python -m pangenome.bwt.assign_reads` assigns reads by backward search.

- **Tracked results are forward-strand.** Everything under `results/bwt_similarity*/` was computed before the change. Rerunning a similarity tool writes both-strand numbers to the same paths (run counts and r/n change; rankings barely do). Either regenerate them all or rerun with `--forward-only`.
- **Still forward-strand:** `archive/midpoint/midpoint_figures.py` (calls `build_bwt_sais` and `measures` directly). `midpoint_figures_all_methods.py` calls `similarity()`, so a rerun of it would mix both-strand timings into forward-strand figures; do not rerun it without converting it.
- **Read truth is forward-strand.** `present_in` / `source_in` come from exact search of forward strands only (`archive/old_simulator/truth.py`), while the index finds a read on either strand. On the full-size ALF set 8 of 10,000 error-free reads differ for that reason alone. Make the truth either-strand, or score with `--forward-only`.
- **The de Bruijn side has no read assignment yet**, and it is also forward-strand (k-mers are not canonical).
- **Voting is exact pieces only.** Reads with errors are assigned by greedy exact pieces of at least 20 bases; there is no alignment, so a read whose errors leave no 20-base piece is unassigned, and indel errors are untested (the sampler makes substitutions only).

## ropebwt3 comparison
`experiments/ropebwt3_comparison.py` (results in `results/ropebwt3_comparison/`) checks our BWT against ropebwt3's and times both. Open points it showed:
- **The document array is 8 bytes per BWT character** (`FMIndex` stores it as int64): 1.19 GB of our 1.43 GB index for 16 genomes of 4.6 Mb. A uint8/uint16 array would cut it to 149/297 MB.
- **Nothing is run-length encoded.** ropebwt3's file for the same BWT is 22 MB.
- **Search timing used only 5,000 reads**, so ropebwt3's time is mostly loading its index. A fair throughput figure needs a much larger read set.
- Our index cannot be saved and reloaded, so every query session pays for the build.

## Index steps (pangenome/bwt/index/)
The index now exists as steps, each one change on top of the last, all kept runnable; `python -m experiments.ropebwt3_comparison run --ropebwt3 PATH [--full] [--steps ...]` measures any of them (results in `results/ropebwt3_comparison/steps.tsv`). Done: `narrow_doc`, `sais32`, `narrow_occ`, `stored`, `run_length`.
- **The document array is now 84% of the index** (148.5 of 177 MB for 16 genomes of 4.6 Mb; the run-length BWT with its block table is 28 MB, ropebwt3's file 22 MB). Run-length encoding does not help it: it changes value at 147 of 148.5 million rows. It needs a different idea (for example one genome set per BWT run or per sampled row), within the no-suffix-array scope.
- **Still open:** 1-byte text, names inside the suffix array, and bit flags in SA-IS (build memory); reverse strands built without Python strings; threaded read assignment; memory-mapped load.
- **Build peak memory and time are single noisy runs on a 16 GB laptop** (the 16-genome build peak moved by 500 MB between two runs). Repeat on the compute server before quoting them in the writeup. Index sizes are exact.
- The similarity tools take `--builder` (any of `pangenome/bwt/construction`), but their defaults are unchanged (prefix doubling; SA-IS 64-bit for `similarity_sais`). The full-size similarity runs have not been repeated with a faster builder.

## Construction algorithms (pangenome/bwt/construction/)
Six builders side by side, compared by `python -m experiments.bwt_construction run [--full]` (results in `results/bwt_construction/construction.tsv`). SA-IS is the only family whose cost does not depend on how similar the genomes are.
- `sais_compact` saved less build memory than its arrays suggest (about 10% against `sais32`, not the roughly 40% estimated). The peak has probably moved to another phase; profile before building on it. It is not yet a step of `pangenome/bwt/index`.
- `bucket_sort` and `merge` use the least memory but slow down with similarity; see their module docstrings.
- `pfp` (prefix-free parsing) is the only builder that gets cheaper as genomes get more similar: at 16 full genomes it beats SA-IS at 0.1% divergence and loses at 1% unless triggers are made frequent (`pfp:10:20`). Open: (a) its working arrays are 20 bytes per dictionary character (owner, terminator counts, suffix array, LCP, rank) and could be about halved; (b) about 1.1 GB of every builder's peak at 16 full genomes is shared input and output (genome strings, encoded text, the two output arrays), which now hides PFP's small workspace; streaming the genomes in and writing run-length output directly would expose it; (c) choose the trigger frequency from the data; (d) run it on the real E. coli set and at 100+ genomes, where it should matter most.
- `dc3` and `insertion` (dynamic BWT, the ropebwt/BCR family) are in and measured. `insertion` stores plain bytes per block; ropebwt's run-length blocks would make it faster and smaller on similar genomes, and it is the only builder that could add a genome to an existing index (not exposed yet).
- Not tried: direct induced BWT (Okanohara and Sadakane 2009). It needs to be done from the paper: the saving depends on how the induced entries are queued and compressed.
- Single runs on the laptop; `prefix_doubling` was not run at 16 full genomes (too much memory for 16 GB).

## After the reorganization of pangenome/bwt
Layout: `text.py`, `collection.py`, `construction/`, `index/`, `similarity/`, `assign_reads.py`; shared experiment helpers in `experiments/common.py`; the midpoint scripts in `archive/midpoint/`. Results were checked identical before and after.
- **Not unified:** figure styling (palette, axes helpers) is still repeated in `accuracy_stress.py`, `read_assignment.py`, `debruijn_colored.py` and the midpoint scripts. Each figure is laid out differently, so only the colours and the axis style would be shared.
- **`both_strands` still defaults to False in the builders and True in the index and similarity tools.** Changing either default would change what existing calls compute, so it was left.
- **`archive/midpoint/midpoint_figures_all_methods.py` imports `experiments.debruijn_colored`**, which now runs on ALF data. The midpoint figures can no longer be reproduced exactly by rerunning it; the files in `results/midpoint_figures*/` are the record.
- `merge` and `pfp` still report their statistics through module globals (`PASSES`, `STATS`).

## Old simulator marked as old
The in-house simulator is now `archive/old_simulator/` (`python -m archive.old_simulator`), its data `data/old_synthetic` and `data/old_synthetic_small`, its results in folders named `*_old_simulator` or `old_synthetic_*`, its tests `tests/test_old_simulator.py`. What was shared and not specific to it moved to `sequences/` (`seq`, `collection`, `sampling`, `truth`).
- **Current code that still calls the old package:** `python -m alfsim samples` and `python -m realdata samples` (the read and query sampler, `old_simulator.cli._samples_for`), `alfsim` reference loading (`load_reference`, `python -m old_simulator fetch-reference`), and the unrelated control (`simulate_control` in `experiments/alf_data.py`; `data/old_synthetic_small/control` in `experiments/bwt_construction.py` and `experiments/debruijn_colored.py`). Moving the sampler out would mean separating it from the variant log types it annotates reads with.
- The compute server's data folders still have the old names (`data/synthetic*`); rename them there or regenerate before running anything that reads them.
- `machine.txt` files inside old result folders record the collection path as it was when they were measured (`data/synthetic/...`); they were left as written.
- Manifests keep the key `simulator_version`, so existing collections still load.

## Libraries in place of custom code
scipy (Spearman), pandas (experiment tables) and Biopython (FASTA, reverse complement, Newick and tree path lengths) replaced the project's own versions. Checked on the existing data: FASTA files read and written byte-identical, every saved table unchanged by a read and a write, every figure byte-identical, Spearman equal to within 1e-16, tree distances within 2e-16.
- **The compute server's environment needs the three packages** (`conda env update -f environment.yml`) before anything runs there.
- `read_fasta` no longer keeps trailing spaces in a header line (Biopython strips them); no file in the project has any.
- The frozen `archive/midpoint/midpoint_figures.py` keeps its own plain table reader; only its Newick parsing moved to Biopython.
- Not switched: the old simulator writes its own Newick (`old_simulator.genomes.newick`), and UPGMA in the midpoint figure is still custom (scipy has `scipy.cluster.hierarchy.linkage(method="average")`).

## Simplification pass (archive, shared experiment code, one similarity command)
What changed, so the older notes above can be read against it:
- `archive/` now holds the old simulator, the midpoint scripts and every old result. Nothing outside it depends on it except tests. The notes above about current code calling the old package, and about the midpoint script importing the live de Bruijn experiment, no longer apply: the sampler, the reference download and the random control are in `sequences/`, and the midpoint scripts have their own frozen copy of that experiment (`archive/midpoint/debruijn_colored.py`).
- One similarity command: `python -m pangenome.bwt.similarity --method {sweep,parallel,naive,naive_parallel} --builder NAME`. The separate `similarity_naive`, `similarity_sais`, `similarity_parallel`, `similarity_naive_parallel` commands are gone (`similarity_sais` is `--builder sais`).
- `pangenome/scoring.py` scores either measure; `sequences/collection.py` is the one module for collections on disk; `experiments/figures.py` is the one place for figure styling; `experiments/debruijn_colored_figures.py` holds that experiment's plots.
- Tests run with `python -m pytest`. ALF's alignments are read with `Bio.AlignIO` (checked identical on all 43 runs in `data/`).

Still open:
- **Tests use the archived simulator** to make small collections with a known truth (`test_bwt_similarity.py`, `test_debruijn_similarity.py`, `test_fm_index.py`, `test_realdata.py`). Replacing those fixtures with ALF runs would need ALF installed wherever the tests run.
- **Figure colours moved by one shade** in `accuracy_stress` and `read_assignment` (tick and footnote grey), now that every figure takes its palette from `experiments/figures.py`. The saved PNGs are from before; they change slightly when next redrawn.
- `experiments.debruijn_colored`'s spectrum figure prints the collection table in its footnote; the control now reads "random control" there.
- The compute server needs `conda env update -f environment.yml` and the new layout before the full-size runs.

## Colored de Bruijn graph: both strands, compact table, read assignment
- `pangenome/colored_debruijn/` now has `canonical.py` (step `dict`: k-mers in canonical form, both strands), `packed.py` (step `packed`: sorted 64-bit k-mers, a color number each, numpy + numba) and `assign_reads.py` (a vote per k-mer per genome). `similarity` and `assign_reads` take `--step` and `--forward-only`; the default is both strands, as on the BWT side. `graph.py` is unchanged.
- Read scoring (`score_reads`, `read_truth`, `default_read_files`) moved to `pangenome/scoring.py`, shared by both methods.

Still open:
- **The experiments still measure the forward-strand graph.** `experiments/accuracy_stress.py` and `experiments/debruijn_colored.py` pass `both_strands=False` / `--forward-only`, so they keep reproducing their saved tables. Comparing against the both-strand BWT is fairer with both strands on the graph too: drop those arguments and rerun (the k sweep, spectrum and growth parts of `debruijn_colored` call `graph.build_graph` directly and would need the table classes instead).
- **No experiment compares read assignment between the two methods yet.** `experiments/read_assignment.py` runs the BWT only; the graph can be added as a second method using `pangenome.colored_debruijn.assign_reads.assign` and the same `score_reads`.
- The packed step needs k <= 32 and its build peaks well above the finished table (about 2.6 GB for 16 genomes of 4.6 Mb, table 163 MB): the sort holds every k-mer of every genome at once. Merging genomes in one at a time would cap that.
- The dictionary step keeps k-mers that contain a character other than A, C, G, T; the packed step skips them. The collections in `data/` have none.
