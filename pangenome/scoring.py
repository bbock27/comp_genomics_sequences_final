"""What both indexes share after counting: votes become an assignment
(top_voted), a distance matrix is compared with a reference one, and read
assignments with the true genome sets of the reads.

Everything here takes arrays and lists and returns numbers. Loading genomes,
truth and reads is done in pangenome.data.
"""

import numpy as np
from scipy.stats import spearmanr


def spearman(x, y):
    """Spearman rank correlation (ties share their average rank)."""
    return float(spearmanr(x, y).statistic)


def agreement(distance, reference):
    """How well a distance matrix (lower = closer) agrees with a reference one.
    Returns the Spearman rank correlation over all pairs, and the number of
    genomes whose nearest neighbour by the distance is also a nearest
    neighbour by the reference (ties in the reference all count)."""
    d = len(distance)
    iu = np.triu_indices(d, 1)
    m = distance.astype(float)
    t = reference.astype(float)
    np.fill_diagonal(m, np.inf)
    np.fill_diagonal(t, np.inf)
    best = m.argmin(axis=1)
    nearest = int(sum(t[a, best[a]] <= t[a].min() * (1 + 1e-9) for a in range(d)))
    # if every pair has the same distance there is nothing to rank
    correlation = 0.0 if np.ptp(distance[iu]) == 0 else spearman(distance[iu], reference[iu])
    return correlation, nearest


def score_reads(ids, assigned, truth):
    """Compare assigned genome sets with the true ones. The true set of a read
    is every genome that contains its error-free original. truth is
    {read id: (source genome, true set)}; reads not in truth are skipped.

    exact_set     reads whose assigned set equals the true set
    source_found  reads whose source genome is in the assigned set
    precision     assigned genomes that are true, averaged over assigned reads
    recall        true genomes that were assigned, averaged over reads
    """
    exact = found = scored = with_assignment = 0
    precision = recall = 0.0
    for read_id, got in zip(ids, assigned):
        if read_id not in truth:
            continue
        source, want = truth[read_id]
        scored += 1
        exact += got == want
        found += source in got
        shared = len(set(got) & set(want))
        if got:
            with_assignment += 1
            precision += shared / len(got)
        recall += shared / len(want) if want else float(not got)
    return {
        "reads": scored, "assigned": with_assignment, "exact_set": exact, "source_found": found,
        "precision": precision / with_assignment if with_assignment else 0.0,
        "recall": recall / scored if scored else 0.0,
    }


def top_voted(votes):
    """For each row of votes (one read), the genomes that tie for the most
    votes, in increasing order. A read with no votes gets []."""
    best = votes.max(axis=1, initial=0)
    return [np.nonzero(row == top)[0].tolist() if top > 0 else [] for row, top in zip(votes, best)]
