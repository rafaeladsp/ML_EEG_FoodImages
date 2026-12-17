"""Report matched ROC AUC curves and two paired HMP contrasts."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy import ndimage, stats

from .matched import LABELS

BASELINES = ("prompt", "response")


def group_report(results, out, permutations=5000, write_participants=True):
    """Write participant-level, summary and paired results in recording order.

    write_participants=False skips participants.csv, for callers that already
    write it once for several reports (general_hmp: real and shuffled answers).
    """
    included = [r for r in results if r["status"] == "ok"]
    if not included:
        raise ValueError("No eligible participants")
    if len(included) < 3:
        for name in ("paired_tests.csv", "paired_clusters.csv"):
            if (out / name).exists():
                raise ValueError(
                    "Use a separate output folder for a small run to avoid stale tests"
                )
    if write_participants:
        pd.DataFrame(
            [
                {
                    k: v
                    for k, v in r.items()
                    if k not in ["curves", "times", "epochs", "images", "fingerprint"]
                }
                for r in results
            ]
        ).to_csv(out / "participants.csv", index=False, float_format="%.4f")
    times = np.array(included[0]["times"])
    matrices = {label: np.array([r["curves"][label] for r in included]) for label in LABELS}
    if not all(np.array_equal(times, r["times"]) for r in included):
        raise ValueError("Participants have different time grids")
    if any(
        m.shape != (len(included), len(times)) or not np.isfinite(m).all()
        for m in matrices.values()
    ):
        raise ValueError("Missing or nonfinite AUC for an included participant")
    fig = Figure(figsize=(10, 4))
    ax = fig.subplots()
    rows = []
    summaries = []
    for label, m in matrices.items():
        for r, curve in zip(included, m):
            rows.extend(
                dict(subject=r["subject"], alignment=label, time_ms=t, auc=a)
                for t, a in zip(times, curve)
            )
        mean = m.mean(axis=0)
        sem = stats.sem(m, axis=0) if len(m) > 1 else np.zeros_like(times)
        summaries.extend(
            dict(alignment=label, time_ms=t, mean_auc=a, sem_auc=s, n=len(m))
            for t, a, s in zip(times, mean, sem)
        )
        line = ax.plot(times, mean, label=label)[0]
        ax.fill_between(times, mean - sem, mean + sem, color=line.get_color(), alpha=0.15)
    pd.DataFrame(rows).to_csv(out / "curves_detail.csv", index=False, float_format="%.4f")
    pd.DataFrame(summaries).to_csv(out / "curves_summary.csv", index=False, float_format="%.4f")
    ax.axhline(0.5, color="gray", ls="--")
    ax.axvline(0, color="gray", ls="--")
    ax.set(
        xlabel="Time relative to each alignment landmark (ms)",
        ylabel="AUC",
        title=f"Healthy? — identical trials and folds (n={len(included)})",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "alignment_comparison.png", dpi=160)
    # Predefined primary comparison: mean curve over the entire common grid.
    # No choosing peaks/windows using the test curves. Paired sign flips; Holm over 2 tests.
    if len(included) < 3:
        return
    differences = np.stack([matrices["hmp3"] - matrices[baseline] for baseline in BASELINES])
    rng = np.random.default_rng(42)
    signs = rng.choice([-1, 1], size=(permutations, len(included)))
    paired_tests(differences, signs).to_csv(
        out / "paired_tests.csv", index=False, float_format="%.6f"
    )
    temporal_clusters(differences, signs, times).to_csv(
        out / "paired_clusters.csv", index=False, float_format="%.6f"
    )


def paired_tests(differences, signs):
    """Two-sided whole-window sign flips with Holm step-down adjustment."""
    permutations, n_subjects = signs.shape
    pvalues = []
    comparisons = []
    for baseline, diff in zip(BASELINES, differences):
        per_subject = diff.mean(axis=1)
        observed = per_subject.mean()
        null = signs @ per_subject / len(per_subject)
        p = (1 + np.sum(abs(null) >= abs(observed))) / (permutations + 1)
        pvalues.append(p)
        comparisons.append(
            dict(
                comparison="hmp3_minus_" + baseline,
                mean_delta_auc=observed,
                p_two_sided=p,
                n=n_subjects,
            )
        )
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    last = 0
    for rank, index in enumerate(order):
        last = max(last, min(1, pvalues[index] * (len(order) - rank)))
        adjusted[index] = last
    for r, p in zip(comparisons, adjusted):
        r["p_holm"] = p
    return pd.DataFrame(comparisons)


def temporal_clusters(differences, signs, times):
    """Use the largest absolute cluster mass across both signs and contrasts."""
    permutations, n_subjects = signs.shape

    # Exploratory paired temporal clusters: correct jointly over times and both comparisons.
    def tstat(a):
        sd = a.std(axis=-2, ddof=1) / np.sqrt(a.shape[-2])
        return np.divide(a.mean(axis=-2), sd, out=np.zeros_like(sd), where=sd > 0)

    threshold = stats.t.ppf(0.975, n_subjects - 1)

    def clusters(t):
        found = []
        for direction in [1, -1]:
            labels, n = ndimage.label(direction * t > threshold)
            for k in range(1, n + 1):
                ix = np.flatnonzero(labels == k)
                found.append((ix, float(np.abs(t[ix]).sum())))
        return found

    observed = tstat(differences)
    nullmax = []
    for sign in signs:
        ts = tstat(differences * sign[None, :, None])
        nullmax.append(max([mass for curve in ts for _, mass in clusters(curve)], default=0))
    cluster_rows = []
    for baseline, curve in zip(BASELINES, observed):
        for ix, mass in clusters(curve):
            cluster_rows.append(
                dict(
                    comparison="hmp3_minus_" + baseline,
                    start_ms=times[ix[0]],
                    end_ms=times[ix[-1]],
                    direction="hmp3_higher" if curve[ix[0]] > 0 else "hmp3_lower",
                    p_corrected=(1 + np.sum(np.array(nullmax) >= mass)) / (permutations + 1),
                )
            )
    return pd.DataFrame(
        cluster_rows, columns=["comparison", "start_ms", "end_ms", "direction", "p_corrected"]
    )
