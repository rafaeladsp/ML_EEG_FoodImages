"""Leave one participant out and decode healthiness with a Yes-minus-No template."""

import json
import sys
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT.parents[1]))
from hmp_analyses.alignment_comparison.matched import LABELS as ALIGNMENTS
from hmp_analyses.alignment_comparison.matched import (
    N_FOLDS,
    arguments,
    fingerprint,
    inclusion_status,
    input_stamp,
    load_pair,
    run_subjects,
)
from hmp_analyses.alignment_comparison.reporting import group_report

SHUFFLE_SEED = 12345


def prepare(subject, native, hmp, cache_dir, key):
    """Extract three aligned feature arrays once per participant and input version."""
    cache = Path(cache_dir) / f"{subject}.npz"
    if cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as z:
                if str(z["key"].item()) == key:
                    return subject
        except (BadZipFile, OSError, ValueError, KeyError, EOFError):
            pass  # Interrupted write or an incompatible cache. Rebuild from EEG.
    arrays, y, images, times, meta = load_pair(native, hmp, subject)
    tmp = cache.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            key=key,
            X=np.stack(arrays).astype(np.float32),
            y=y,
            images=np.asarray(images, dtype=str),
            times=times,
            metadata=json.dumps(meta),
        )
    tmp.replace(cache)
    return subject


def template_fold(data, train_images, test_images, labels):
    """Fit on source participants and training images only. No target calibration."""
    n = len(data)
    # X axes are alignment, trial, electrode, bin. Subtracting the target's
    # sufficient statistics lets one pass train all leave-one-out models.
    if np.intersect1d(train_images, test_images).size:
        raise ValueError("Training and test images overlap")
    patterns = []
    sums = []
    squares = []
    counts = []
    test_masks = []
    for s, d in enumerate(data):
        tr = np.isin(d["images"], train_images)
        te = np.isin(d["images"], test_images)
        test_masks.append(te)
        X = d["X"][:, tr].astype(np.float64)
        y = labels[s][tr]
        if len(np.unique(y)) != 2:
            raise ValueError(f"{d['subject']}: source training fold has only one class")
        patterns.append(X[:, y == 1].mean(axis=1) - X[:, y == 0].mean(axis=1))
        sums.append(X.sum(axis=1))
        squares.append((X * X).sum(axis=1))
        counts.append(int(tr.sum()))
    patterns = np.asarray(patterns)
    sums = np.asarray(sums)
    squares = np.asarray(squares)
    counts = np.asarray(counts)
    total_pattern = patterns.sum(axis=0)
    total_sum = sums.sum(axis=0)
    total_sq = squares.sum(axis=0)
    total_n = counts.sum()
    output = []
    for s, d in enumerate(data):
        # Global feature scaling from OTHER participants' TRAINING images.
        # It is fitted without any EEG or labels from the held-out participant.
        count = total_n - counts[s]
        mean = (total_sum - sums[s]) / count
        variance = np.maximum((total_sq - squares[s]) / count - mean * mean, 0)
        scale = np.sqrt(variance)
        scale = np.where(scale > 1e-12, scale, 1.0)
        template = (total_pattern - patterns[s]) / (n - 1) / scale
        te = test_masks[s]
        X = (d["X"][:, te].astype(np.float64) - mean[:, None]) / scale[:, None]
        scores = np.einsum("aict,act->ait", X, template)
        output.append((te, scores))
    return output


def fold_auc(y, scores):
    """AUC for each landmark and bin, using average ranks for tied scores."""
    n_yes = int(y.sum())
    n_no = len(y) - n_yes
    if not n_yes or not n_no:
        return None
    ranks = stats.rankdata(scores, axis=1)
    return (ranks[:, y == 1, :].sum(axis=1) - n_yes * (n_yes + 1) / 2) / (n_yes * n_no)


def decode(data, repeats, seed=0):
    """Average valid fold AUCs. The same global image folds apply to all participants."""
    images = np.unique(np.concatenate([d["images"] for d in data]))
    if len(images) < N_FOLDS:
        raise ValueError("Too few distinct images for cross-validation")
    rng = np.random.default_rng(SHUFFLE_SEED)
    real = [d["y"] for d in data]
    conditions = {"real": real, "shuffled": [rng.permutation(y) for y in real]}
    shape = (len(data), len(ALIGNMENTS), len(data[0]["times"]))
    results = {key: np.zeros(shape) for key in conditions}
    counts = {key: np.zeros(shape, dtype=int) for key in conditions}
    for repeat in range(repeats):
        splitter = KFold(N_FOLDS, shuffle=True, random_state=seed + repeat)
        for fold, (train, test) in enumerate(splitter.split(images), 1):
            for label, labels in conditions.items():
                predictions = template_fold(data, images[train], images[test], labels)
                for s, (mask, scores) in enumerate(predictions):
                    auc = fold_auc(labels[s][mask], scores)
                    if auc is not None:
                        results[label][s] += auc
                        counts[label][s] += 1
            print(
                f"General: repeat {repeat+1}/{repeats}, image fold {fold}/{N_FOLDS} complete",
                flush=True,
            )
    for label in results:
        if np.any(counts[label] == 0):
            raise ValueError(f"No valid test fold for at least one participant ({label})")
        results[label] /= counts[label]
    return results, counts


def load_features(subjects, cache_dir):
    """Preserve recording order for label shuffles, including after parallel extraction."""
    data = []
    metadata = {}
    for subject in subjects:
        with np.load(cache_dir / f"{subject}.npz", allow_pickle=False) as z:
            meta = json.loads(z["metadata"].item())
            meta["status"] = inclusion_status(meta)
            metadata[subject] = meta
            if meta["status"] == "ok":
                data.append(
                    dict(subject=subject, X=z["X"], y=z["y"], images=z["images"], times=z["times"])
                )
    return data, metadata


def cached_scores(data, path, key, repeats):
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as z:
                if z["key"].item() == key:
                    return (
                        {k: z[k] for k in ("real", "shuffled")},
                        {k: z["fold_counts_" + k] for k in ("real", "shuffled")},
                    )
        except (BadZipFile, OSError, ValueError, KeyError, EOFError):
            pass
    scores, counts = decode(data, repeats)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            key=key,
            **scores,
            fold_counts_real=counts["real"],
            fold_counts_shuffled=counts["shuffled"],
            subjects=[d["subject"] for d in data],
            times=data[0]["times"],
        )
    tmp.replace(path)
    return scores, counts


def write_reports(out, data, metadata, scores, counts):
    """Write both matched comparisons and one descriptive control per subject."""
    for label, values in scores.items():
        dest = out / label
        dest.mkdir(exist_ok=True)
        report = []
        for i, d in enumerate(data):
            curves = {a: values[i, j].tolist() for j, a in enumerate(ALIGNMENTS)}
            report.append(dict(**metadata[d["subject"]], times=d["times"].tolist(), curves=curves))
        group_report(report, dest, write_participants=False)  # written once in main()
    rows = []
    for a, label in enumerate(ALIGNMENTS):
        real = scores["real"][:, a].mean(axis=1)
        shuffled = scores["shuffled"][:, a].mean(axis=1)
        for i, d in enumerate(data):
            rows.append(
                dict(
                    subject=d["subject"],
                    alignment=label,
                    mean_auc=real[i],
                    mean_shuffled_auc=shuffled[i],
                    delta=real[i] - shuffled[i],
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "real_vs_shuffled_detail.csv", index=False, float_format="%.4f")
    frame.groupby("alignment")[["mean_auc", "mean_shuffled_auc", "delta"]].mean().to_csv(
        out / "real_vs_shuffled_summary.csv", float_format="%.4f"
    )
    # All three landmarks share the same labels and trial masks.
    pd.DataFrame(
        {
            "subject": [d["subject"] for d in data],
            **{label: values[:, 0, 0] for label, values in counts.items()},
        }
    ).to_csv(out / "valid_folds.csv", index=False)


def main():
    args = arguments(ROOT, __doc__, general=True)
    out = args.out
    cache_dir = out / "features"
    cache_dir.mkdir(exist_ok=True)
    stamp = input_stamp([args.native, args.hmp], __file__)
    key = fingerprint(stamp)
    run_subjects(prepare, args.subjects, args.workers, args.native, args.hmp, cache_dir, key)
    data, metadata = load_features(args.subjects, cache_dir)
    pd.DataFrame(
        [{k: v for k, v in r.items() if k not in ("images", "epochs")} for r in metadata.values()]
    ).to_csv(out / "participants.csv", index=False)
    if len(data) < 3:
        raise ValueError("Need at least three eligible participants")
    result_key = fingerprint([key, args.repeats, [d["subject"] for d in data]])
    with threadpool_limits(limits=1):
        scores, counts = cached_scores(data, out / "general_scores.npz", result_key, args.repeats)
        write_reports(out, data, metadata, scores, counts)
    protocol = dict(
        **stamp,
        n_subjects=len(data),
        repeats=args.repeats,
        folds=N_FOLDS,
        seed=0,
        shuffle_seed=SHUFFLE_SEED,
        method="Equal-weight mean Yes-minus-No template from all other participants",
        normalization="Per-feature mean and SD pooled over source training trials only",
        data="Same finite health trials across question, response and HMP3",
        scoring="Mean of valid fold AUCs per bin. Exclude single-class test folds.",
        shuffled="One fixed permutation within each participant, reused across landmarks and folds",
        inference="Exploratory paired sign flips. Participants share training observations. Upstream HMP fitting is external.",
    )
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(f"FINISHED: general model, {len(data)} participants", flush=True)


if __name__ == "__main__":
    main()
