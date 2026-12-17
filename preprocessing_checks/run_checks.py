"""Exploratory paired EEG preprocessing checks; xarray + sklearn."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from tools import native_file

VARIANTS = [
    "reference",
    "moving_average_11",
    "highpass_1Hz",
    "highpass_2Hz",
    "highpass_3Hz",
    "reject_100uV",
]


def tasks_for_event(trial, event):
    """Copy each judgement to all views of its image and verify the response hand."""
    groups = trial.food_image_code.values.astype(str)
    questions = trial.event_type.values.astype(str)
    answers = trial.resp_choice.values.astype(str)
    for target, q in [
        ("healthiness", "health"),
        ("tastiness", "taste"),
        ("willingness", "decision"),
    ]:
        selected = (questions == q) & np.isin(answers, ["Yes", "No"])
        codes = groups[selected]
        if len(codes) != len(np.unique(codes)):
            raise ValueError(f"Duplicate {q} trial for the same image")
        mapping = dict(zip(codes, answers[selected] == "Yes"))
        valid = np.array([g in mapping for g in groups])
        labels = np.array([mapping.get(g, False) for g in groups], dtype=int)
        yield target, labels, valid, False
    if event == "choice":
        positions = trial.button_position.values.astype(str)
        side = trial.resp_position.values.astype(str)
        valid = (
            np.isin(positions, ["YN", "NY"])
            & np.isin(answers, ["Yes", "No"])
            & np.isin(side, ["Left", "Right"])
        )
        right = ((positions == "YN") & (answers == "No")) | (
            (positions == "NY") & (answers == "Yes")
        )
        if not np.all(right[valid] == (side[valid] == "Right")):
            raise ValueError("YN/NY mapping mismatch")
        yield "response_side", right.astype(int), valid & (questions == "health"), True


def preprocess(raw, variant, sfreq):
    """Apply one variant to intact epochs. Amplitude rejection is window-specific."""
    if variant in ("reference", "reject_100uV"):
        return raw
    if variant == "moving_average_11":
        return uniform_filter1d(raw, 11, axis=-1, mode="reflect")
    if variant not in VARIANTS:
        raise ValueError(f"Unknown preprocessing variant {variant}")
    hz = int(variant.removeprefix("highpass_").removesuffix("Hz"))
    sos = butter(4, hz, btype="highpass", fs=sfreq, output="sos")
    return sosfiltfilt(sos, raw, axis=-1)


def folds(y, g):
    """Stratify unique images and expand the folds back to all views."""
    images, idx = np.unique(g, return_index=True)
    labels = y[idx]
    if np.unique(labels).size != 2 or np.bincount(labels.astype(int)).min() < 5:
        return []
    return [
        (np.isin(g, images[a]), np.isin(g, images[b]))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(images, labels)
    ]


def score(X, y, splits, keep):
    aucs = []
    accs = []
    for train, test in splits:
        train = train & keep
        test = test & keep
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
            return np.nan, np.nan, "insufficient_classes_after_rejection"
        # One common scale, fitted on training only; no per-electrode z-score.
        scale = np.sqrt(np.mean(X[train] ** 2))
        if not np.isfinite(scale) or scale <= 0:
            return np.nan, np.nan, "invalid_scale"
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        clf.fit(X[train] / scale, y[train])
        aucs.append(roc_auc_score(y[test], clf.decision_function(X[test] / scale)))
        accs.append(accuracy_score(y[test], clf.predict(X[test] / scale)))
    return (
        (np.mean(aucs), np.mean(accs), "ok")
        if aucs
        else (np.nan, np.nan, "insufficient_image_classes")
    )


def run(subjects=None, data_file=None, output_dir=None):
    subjects = (
        list(subjects)
        if subjects is not None
        else pd.read_csv(ROOT / "ratings_35_participants/subjects.csv").participant_id.tolist()
    )
    data_file = native_file(data_file)
    out = Path(output_dir or ROOT / "preprocessing_checks/results")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for subject in subjects:
        with xr.open_dataset(data_file, engine="netcdf4") as ds:
            s = ds.sel(recording=subject + "_task-categorisation")
            sf = float(ds.attrs["sfreq"])
            times = ds["sample"].values / sf * 1000
            for event in ["display", "choice"]:
                trial = s.isel(epoch=np.flatnonzero(s.event_name.values == event))
                raw = trial.data.transpose("epoch", "channel", "sample").values.astype(float)
                groups = trial.food_image_code.values.astype(str)
                processed = {v: preprocess(raw, v, sf) for v in VARIANTS}
                for target, y, valid, response_aligned in tasks_for_event(trial, event):
                    aligned = []
                    # Fixed 500-ms windows, chosen before inspecting scores.
                    if response_aligned:
                        rt = trial.response_time.values.astype(float) * 1000
                        grid = np.arange(-400, 100, 1000 / sf)
                        valid &= (
                            np.isfinite(rt)
                            & (rt + grid[0] >= times[0])
                            & (rt + grid[-1] <= times[-1])
                        )
                        for variant in VARIANTS:
                            z = processed[variant]
                            a = np.empty((len(z), z.shape[1], len(grid)))
                            for i in range(len(z)):
                                for c in range(z.shape[1]):
                                    a[i, c] = (
                                        np.interp(grid + rt[i], times, z[i, c])
                                        if np.isfinite(rt[i])
                                        else np.nan
                                    )
                            aligned.append(a)
                        window_name = "response_-400_100ms"
                    else:
                        lo, hi = (200, 700) if event == "display" else (500, 1000)
                        mask = (times >= lo) & (times < hi)
                        aligned = [processed[v][:, :, mask] for v in VARIANTS]
                        window_name = f"{event}_{lo}_{hi}ms"
                    indices = np.flatnonzero(valid)
                    yy = y[indices]
                    gg = groups[indices]
                    splits = folds(yy, gg)
                    # Raw-window threshold is label-independent, applied before averaging.
                    clean = np.max(np.abs(aligned[0][indices]), axis=(1, 2)) <= 1e-4
                    for variant, a in zip(VARIANTS, aligned):
                        keep = clean if variant == "reject_100uV" else np.ones(len(indices), bool)
                        features = a[indices].mean(axis=-1)
                        auc, acc, status = score(features, yy, splits, keep)
                        rows.append(
                            dict(
                                subject=subject,
                                event=event,
                                target=target,
                                window=window_name,
                                variant=variant,
                                model="LDA shrinkage",
                                auc=auc,
                                accuracy=acc,
                                n_before=len(indices),
                                n_kept=int(keep.sum()),
                                n_rejected=int((~keep).sum()),
                                status=status,
                            )
                        )
                        # Same clean trials without rejection is numerically identical to rejection;
                        # changed trial composition must be considered when interpreting gains.
        pd.DataFrame(rows).to_csv(out / "detail.csv", index=False, float_format="%.4f")
        print(f"{subject}: complete ({subjects.index(subject)+1}/{len(subjects)})", flush=True)
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(["event", "target", "window", "variant"])
        .agg(
            n_subjects=("auc", "count"),
            mean_auc=("auc", "mean"),
            std_auc=("auc", "std"),
            mean_accuracy=("accuracy", "mean"),
            mean_trials_kept=("n_kept", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    base = detail[detail.variant == "reference"][["subject", "event", "target", "auc", "accuracy"]]
    comparison = detail.merge(base, on=["subject", "event", "target"], suffixes=("", "_reference"))
    comparison["delta_auc"] = comparison.auc - comparison.auc_reference
    comparison["delta_accuracy"] = comparison.accuracy - comparison.accuracy_reference
    comparison.groupby(["event", "target", "variant"])[
        ["delta_auc", "delta_accuracy"]
    ].mean().reset_index().to_csv(out / "comparison.csv", index=False, float_format="%.4f")
    protocol = dict(
        subjects=subjects,
        variants=VARIANTS,
        sfreq=sf,
        smoothing_points=11,
        smoothing_nominal_ms=11 * 1000 / sf,
        highpass="Butterworth order 4, forward/backward SOS, full available epoch",
        rejection="raw absolute amplitude > 1e-4 V in scored 500-ms window, any channel; per-trial before averaging",
        caveats=[
            "EEG assumed in volts from dataset convention and observed amplitudes; variable lacks unit metadata.",
            "Filtering epoched rather than continuous data has edge effects, especially 1 Hz; offline, noncausal analysis.",
            "Centered smoothing and forward/backward filtering prevent precise causal onset interpretation.",
            "No combined variant or parameter selection on test scores; exploratory multiple comparisons, no significance claim.",
            "Rejection changes test sample composition; not a pure paired performance improvement.",
            "Hand control uses health-question trials only and aligns on recorded response_time.",
            "Question epochs choice are not assumed to already be response-centered.",
        ],
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    return detail, summary


if __name__ == "__main__":
    run()
