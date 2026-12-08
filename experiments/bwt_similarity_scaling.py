"""How the two BWT run-count similarity methods scale: time and memory against genome
size, number of genomes, and variety.

    python -m experiments.bwt_similarity_scaling run     # measure (about 40 minutes)
    python -m experiments.bwt_similarity_scaling plot    # draw the figure

Three sweeps, each varying one thing:

size     genome length, with 8 genomes at 1% divergence
count    number of genomes, each 100 kb at 1% divergence
variety  how different the genomes are, with 8 genomes of 400 kb: identical
         copies, four divergence levels, and unrelated random genomes

Genomes are simulated with ALF from the start of E. coli K-12 (see
experiments.alf_data): the leaves of a random tree at the given root-to-leaf
divergence. "identical" is copies of the reference and "unrelated" is random
genomes. Both methods index every genome with its reverse complement.

For each point both methods are run twice: once timed, and once under
tracemalloc to record the peak memory of their working arrays. That peak
excludes the genome text itself, which both methods hold in memory.

Results go to results/bwt_similarity_scaling_alf/measurements.tsv and scaling.png.
(archive/results/bwt_similarity_scaling_old_simulator/ holds the earlier run: old simulator, forward strand.)
"""

from __future__ import annotations

import argparse
from pathlib import Path


from pangenome.bwt.similarity import similarity, similarity_naive

from .alf_data import reference_sequence, sweep_genomes
from .common import log, measure, read_table, write_table
from .figures import (BLUE, GRID, INK, INK2, MUTED, ORANGE, SURFACE, format_bytes, format_count, format_seconds,
                      pyplot, save)

OUT = Path("results/bwt_similarity_scaling_alf")
COLUMNS = ["sweep", "label", "genome_length", "num_genomes", "divergence", "method", "seconds", "peak_bytes"]

SIZE_SWEEP = [50_000, 100_000, 200_000, 400_000, 800_000, 1_600_000]
COUNT_SWEEP = [2, 4, 8, 16, 32]
VARIETY_SWEEP = [("identical", 0.0), ("0.01%", 0.0001), ("0.1%", 0.001), ("1%", 0.01), ("10%", 0.1),
                 ("unrelated", None)]


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reference = reference_sequence()
    similarity(sweep_genomes(reference, 2000, 3, 0.01))  # compile the numba loop before timing

    points = [("size", f"{m}", m, 8, 0.01) for m in SIZE_SWEEP]
    points += [("count", f"{d}", 100_000, d, 0.01) for d in COUNT_SWEEP]
    points += [("variety", label, 400_000, 8, div) for label, div in VARIETY_SWEEP]

    rows = []
    for sweep, label, length, count, divergence in points:
        genomes = sweep_genomes(reference, length, count, divergence)
        for method in ("single", "naive"):
            seconds, peak = measure(SERIES[method][2], genomes)
            rows.append([sweep, label, length, count, "-" if divergence is None else divergence, method,
                         f"{seconds:.3f}", peak])
            write_table(OUT / "measurements.tsv", COLUMNS, rows)  # after every measurement, so a stopped run keeps them
            log(f"{sweep:8s}{label:>10s}  {method:6s}  {seconds:8.2f} s  {peak / 1e6:9.1f} MB")


# --------------------------------------------------------------------------
# plotting
# --------------------------------------------------------------------------

SERIES = {"single": (BLUE, "Single BWT + sweep", similarity), "naive": (ORANGE, "Naive pairwise BWTs", similarity_naive)}


def plot() -> None:
    from matplotlib.ticker import FuncFormatter, NullFormatter

    plt = pyplot()
    table = read_table(OUT / "measurements.tsv")
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8), facecolor=SURFACE, sharey="row")
    sweeps = [("size", "genome_length", "Genome length (bases), 8 genomes"),
              ("count", "num_genomes", "Number of genomes, 100 kb each"),
              ("variety", None, "Divergence between genomes, 8 genomes of 400 kb")]
    measures_ = [("seconds", "Time", format_seconds), ("peak_bytes", "Peak working memory", format_bytes)]

    for r, (field, ylabel, yformat) in enumerate(measures_):
        for c, (sweep, xfield, xlabel) in enumerate(sweeps):
            ax = axes[r][c]
            ax.set_facecolor(SURFACE)
            ends = {}
            for method, (color, _name, _compute) in SERIES.items():
                pts = table[(table["sweep"] == sweep) & (table["method"] == method)]
                xs = pts[xfield].astype(float).tolist() if xfield else list(range(len(pts)))
                ys = pts[field].astype(float).tolist()
                ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE,
                        markeredgewidth=1.5, solid_capstyle="round", solid_joinstyle="round", zorder=3)
                ends[method] = (xs, ys)
            ax.set_yscale("log")
            if xfield:
                ax.set_xscale("log", base=2)
                ax.set_xticks(ends["single"][0])
                ax.xaxis.set_major_formatter(FuncFormatter(format_count))
                ax.xaxis.set_minor_formatter(NullFormatter())
                ax.minorticks_off()
                ax.set_yscale("log")
            else:
                pts = table[(table["sweep"] == sweep) & (table["method"] == "single")]
                ax.set_xticks(range(len(pts)))
                ax.set_xticklabels(pts["label"].astype(str).tolist())
                ax.set_xlim(-0.4, len(pts) - 0.6)
            ax.yaxis.set_major_formatter(FuncFormatter(yformat))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(axis="y", which="major", color=GRID, linewidth=1, zorder=0)
            ax.tick_params(length=0, which="both")
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            if r == 1:
                ax.set_xlabel(xlabel, labelpad=8)
            if c == 0:
                ax.set_ylabel(ylabel, labelpad=8)

            # how many times more the naive method costs at the last point
            single, naive = ends["single"][1], ends["naive"][1]
            ratio = naive[-1] / single[-1]
            text = f"naive {ratio:.0f}× more" if ratio >= 1.5 else (
                f"single {1 / ratio:.0f}× more" if ratio <= 1 / 1.5 else "about equal")
            where = {"size": "at 1.6M bases", "count": "at 32 genomes", "variety": "for unrelated genomes"}[sweep]
            ax.text(0, 1.03, f"{text} {where}", transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5,
                    color=INK2)
            ax.margins(y=0.1)

    titles = ["Growing the genomes", "Adding genomes", "Making genomes more different"]
    for c, title in enumerate(titles):
        axes[0][c].set_title(title, loc="left", fontsize=11.5, color=INK, pad=24, fontweight="bold")

    handles = [plt.Line2D([0], [0], color=color, linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE,
                          markeredgewidth=1.5, label=name) for color, name, _compute in SERIES.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.052, 0.95), ncol=2, frameon=False,
               fontsize=10, labelcolor=INK2, handlelength=2.2, columnspacing=2.5)
    fig.suptitle("Pairwise genome similarity from BWT run counts: cost of the two methods", x=0.06, y=0.985,
                 ha="left", fontsize=14, color=INK, fontweight="bold")
    fig.text(0.06, 0.012, "Both axes are logarithmic except the divergence axis. Working memory excludes the genome "
             "text. One run per point; genomes simulated with ALF from E. coli K-12, both strands indexed.", fontsize=8.5, color=MUTED)
    fig.subplots_adjust(left=0.1, right=0.975, top=0.835, bottom=0.11, wspace=0.09, hspace=0.24)
    save(fig, OUT / "scaling.png", dpi=170)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.bwt_similarity_scaling", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "plot"])
    args = parser.parse_args(argv)
    if args.command == "run":
        run()
    plot()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
