"""Column-wise ROC AUC and sign-flip cluster tests used by the main notebooks."""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata


def auc_columns(y, scores):
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.full(scores.shape[1], np.nan)
    ranks = rankdata(scores, axis=0)
    return (ranks[y == 1].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def t_values(d):
    return d.mean(0) / (d.std(0, ddof=1) / np.sqrt(len(d)) + 1e-12)


def find_clusters(t, threshold, two_sided):
    out = []
    for sign in [1, -1] if two_sided else [1]:
        above = np.concatenate([[False], sign * t > threshold, [False]])
        edges = np.flatnonzero(np.diff(above.astype(int)))
        out += [(a, b, t[a:b].sum()) for a, b in zip(edges[::2], edges[1::2])]
    return out


def cluster_test(d, times, two_sided=False, n_perm=10000, seed=0):
    """d: (participants, time) differences from chance. Returns a DataFrame of clusters with p-values."""
    d = d[~np.isnan(d).any(axis=1)]
    threshold = stats.t.ppf(1 - (0.005 if two_sided else 0.01), len(d) - 1)
    found = find_clusters(t_values(d), threshold, two_sided)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        masses = [
            abs(m)
            for _, _, m in find_clusters(
                t_values(d * rng.choice([-1.0, 1.0], size=(len(d), 1))), threshold, two_sided
            )
        ]
        null[i] = max(masses) if masses else 0.0
    step = times[1] - times[0]
    rows = [
        {
            "from (ms)": round(times[a] - step / 2),
            "to (ms)": round(times[b - 1] + step / 2),
            "mass": m,
            "p": (np.sum(null >= abs(m)) + 1) / (n_perm + 1),
        }
        for a, b, m in found
    ]
    df = pd.DataFrame(rows, columns=["from (ms)", "to (ms)", "mass", "p"])
    df["significant"] = df.p < 0.05
    return df.sort_values("from (ms)").reset_index(drop=True)


def shade(ax, clusters, colour="#f4b6c2"):
    for _, c in clusters[clusters.significant].iterrows():
        ax.axvspan(c["from (ms)"], c["to (ms)"], color=colour, alpha=0.5, lw=0)


def spans(clusters):
    c = clusters[clusters.significant]
    return ", ".join(f"{a}–{b}" for a, b in zip(c["from (ms)"], c["to (ms)"])) or "none"
