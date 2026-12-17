"""Shared code of the FOODEEG analyses, in one module.

Sections:
1. Data paths: locate the EEG files (environment variables or default places).
2. Loading, time-resolved decoding, image features and visual control.
3. Features of the across-participant analyses (image matching, response locking).
4. Statistics: column-wise AUC and cluster permutation tests.
5. General pattern (template) decoder and its controls.
6. Figures of the three final notebooks.

Notebooks import from here, e.g. ``from tools import native_file, decode_time``.
"""

import hashlib
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xarray as xr
from scipy import stats
from scipy.stats import rankdata
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedGroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ==========================================================================
# 1. Data paths  (formerly project_paths.py)
# ==========================================================================

ROOT = Path(__file__).resolve().parent
PILOT_IDS = ("sub-006", "sub-008", "sub-009", "sub-013", "sub-014", "sub-015")


def _resolve(explicit, variable, candidates):
    override = explicit or os.environ.get(variable)
    paths = [Path(override).expanduser()] if override else candidates
    for path in paths:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        f"Set {variable} to the local NetCDF file. Checked " + ", ".join(map(str, paths))
    )


def native_file(path=None):
    """Preprocessed question and image epochs for the full sample."""
    return _resolve(
        path,
        "FOODEEG_NATIVE",
        [
            ROOT / "epoch_data.nc",
            ROOT / "estimation_files/epoch_data.nc",
            ROOT / "hmp_analyses/lab_replication/estimation_files/epoch_data.nc",
            Path.home() / "Downloads/epoch_data.nc",
        ],
    )


def hmp_file(path=None):
    """Lab-provided event-3 export, separate from the native recording."""
    name = "event_wise_activity/epoch_data_3.nc"
    return _resolve(path, "FOODEEG_HMP3", [ROOT / "hmp_analyses/lab_replication" / name, ROOT / name])


def pilot_file():
    """Use the historical six-person subset when available, else select from native."""
    name = "epoch_data_6sujets.nc"
    if os.environ.get("FOODEEG_PILOT"):
        return _resolve(None, "FOODEEG_PILOT", [])
    for path in (ROOT / name, Path.home() / "Downloads" / name):
        if path.is_file():
            return path
    return native_file()


def open_pilot():
    """Open exactly the six recordings used in the pilot without loading 15 GB."""
    import xarray as xr

    ds = xr.open_dataset(pilot_file(), engine="netcdf4")
    try:
        subset = ds.sel(recording=[f"{name}_task-categorisation" for name in PILOT_IDS])
    except Exception:
        ds.close()
        raise
    subset.set_close(ds.close)
    return subset


def worker_count(default=6):
    """Override process parallelism without changing data selection or folds."""
    value = int(os.environ.get("FOODEEG_JOBS", default))
    if value < 1:
        raise ValueError("FOODEEG_JOBS must be positive.")
    return value


# ==========================================================================
# 2. Loading, time-resolved decoding, image features and visual control  (formerly outils.py)
# ==========================================================================

def load_subject(name, data_file=None):
    """Read image epochs, with each image's Healthy answer on all three views."""
    return _load_event(name, "display", data_file)


def load_subject_choice(name, data_file=None):
    """Read question epochs, with each image's Healthy answer on all three questions."""
    return _load_event(name, "choice", data_file)


def _load_event(name, event, data_file):
    """Return EEG (trial, electrode, time_ms), binary labels and image groups."""
    if data_file is None:
        data_file = pilot_file()
    recording = name if name.endswith("_task-categorisation") else f"{name}_task-categorisation"
    with xr.open_dataset(Path(data_file).expanduser(), engine="netcdf4") as ds:
        if recording not in ds.indexes["recording"]:
            raise ValueError(f"Recording not found: {recording}")
        subject = ds.sel(recording=recording)
        epochs = np.flatnonzero(subject["event_name"].values == event)
        trials = subject.isel(epoch=epochs)
        images = trials["food_image_code"].values
        health = trials["event_type"].values == "health"
        answers = trials["resp_choice"].values[health]

        health_images = images[health]
        if np.any(np.isin(images, ["", "nan", "None"])):
            raise ValueError(f"{name}: missing image code.")
        if len(np.unique(health_images)) != len(health_images):
            raise ValueError(f"{name}: several Healthy? trials for one image.")
        if not np.isin(answers, ["Yes", "No"]).all():
            raise ValueError(f"{name}: missing or invalid Healthy? answer.")
        label = dict(zip(health_images, answers == "Yes"))
        missing = set(images) - label.keys()
        if missing:
            raise ValueError(f"{name}: {len(missing)} images without a Healthy? answer.")
        y = np.array([label[image] for image in images], dtype=int)

        time_ms = subject["sample"].values * 1000 / np.asarray(ds.attrs["sfreq"]).item()
        window = np.flatnonzero((time_ms >= -100) & (time_ms <= 1000))
        start, stop = window[0], window[-1] + 1
        X = (
            trials["data"]
            .isel(sample=slice(start, stop))
            .reset_coords(drop=True)
            .rename({"sample": "time_ms"})
            .assign_coords(
                time_ms=time_ms[start:stop],
                food_image_code=("epoch", images),
            )
            .rename("EEG")
            .load()
        )
    return X, y, images


def decode_time(X, y, groups, clf, *, n_splits=5, seed=42, grouped=True):
    """Return the mean AUC at each time point, using the same folds at every time point.

    Pass grouped=False to compare with a per-trial stratified cross-validation.
    Pass a Pipeline if the classifier needs standardisation or PCA.
    """
    eeg = X.transpose("epoch", "channel", "time_ms").values
    y = np.asarray(y)
    groups = np.asarray(groups)
    if y.shape != (len(eeg),) or groups.shape != y.shape:
        raise ValueError("X, y and groups must match trial by trial.")
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Binary AUC requires both classes 0 and 1.")

    if grouped:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = list(cv.split(eeg[:, :, 0], y, groups))
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = list(cv.split(eeg[:, :, 0], y))
    if any(len(np.unique(y[idx])) < 2 for fold in folds for idx in fold):
        raise ValueError("A fold contains only one class. Reduce n_splits.")

    auc = [
        cross_val_score(
            clf, eeg[:, :, t], y, cv=folds, scoring="roc_auc", error_score="raise"
        ).mean()
        for t in range(eeg.shape[2])
    ]
    return xr.DataArray(auc, dims="time_ms", coords={"time_ms": X.time_ms}, name="auc")


def chance_control(X, y, groups, clf, *, n_permutations=20, n_splits=5, seed=42):
    """Return one AUC curve per permutation of the labels across images."""
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive.")
    _, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    y = np.asarray(y)
    image_labels = y[first]
    if not np.array_equal(y, image_labels[inverse]):
        raise ValueError("Each image must have a single label.")

    rng = np.random.default_rng(seed)
    curves = [
        decode_time(
            X,
            rng.permutation(image_labels)[inverse],
            groups,
            clf,
            n_splits=n_splits,
            seed=seed,
        )
        for _ in range(n_permutations)
    ]
    return xr.concat(curves, dim="permutation", join="exact")


def plot_curves(curves):
    """Plot a list of individual curves and return the figure and its axes."""
    auc = xr.concat(list(curves), dim="subject", join="exact")
    fig, ax = plt.subplots()
    for i, curve in enumerate(auc):
        ax.plot(auc.time_ms, curve, color="0.7", label="Subjects" if i == 0 else None)
    ax.plot(auc.time_ms, auc.mean("subject"), color="tab:blue", linewidth=2, label="Mean")
    ax.axhline(0.5, color="0.35", linestyle="--", label="Chance")
    ax.axvline(0, color="0.35", linestyle=":")
    ax.set(xlabel="Time from image onset (ms)", ylabel="ROC AUC")
    ax.legend()
    fig.tight_layout()
    return fig, ax


# Visual control: colour, contrast... of each image

REPO = Path(__file__).parent


def image_features(path):
    """8 visual features of one image (white background excluded)."""
    from PIL import Image  # imported here: not needed on the HMP cluster environment

    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=float)
        hsv = np.asarray(image.convert("HSV"), dtype=float)
    food = ~(rgb > 235).all(axis=2)
    R, G, B = (rgb[..., k][food] for k in range(3))
    rg, yb = R - G, (R + G) / 2 - B
    gy, gx = np.gradient(rgb.mean(axis=2))
    return {
        "red": R.mean(),
        "green": G.mean(),
        "blue": B.mean(),
        "saturation": hsv[..., 1][food].mean(),
        "greenness": (G - (R + B) / 2).mean(),
        "colourfulness": np.sqrt(rg.std() ** 2 + yb.std() ** 2)
        + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2),
        "food area": food.mean(),
        "edge density": np.hypot(gx, gy).mean(),
    }


def load_image_features():
    """Table of the 10 z-scored features, one row per image code ("foodImage.X")."""
    info = pd.read_csv(REPO / "stimuli/FOODEEG_stimuli_info.csv", encoding="utf-8-sig").set_index(
        "foodImageCode"
    )
    mapping = pd.read_csv(REPO / "ratings_6_participants/FOODEEG_p006_ratings.csv")[["stimCode", "stimPath"]]
    rows = []
    for _, m in mapping.iterrows():
        file = m.stimPath.split("/")[-1]
        number = int(file.split(".")[0])
        rows.append(
            {
                "code": f"foodImage.{m.stimCode}",
                "luminance": info.loc[number, "mean_luminance"],
                "contrast": info.loc[number, "RMS_contrast"],
                **image_features(REPO / "stimuli" / file),
            }
        )
    feats = pd.DataFrame(rows).set_index("code")
    return (feats - feats.mean()) / feats.std()


def decode_time_visual_control(X, y, groups, clf, features, *, n_splits=5, seed=42):
    """Like decode_time, but the EEG explained by the image features is removed first.

    In each fold, a linear regression EEG ~ features is fitted on the training
    images only, and its prediction is subtracted from training and test trials.
    """
    eeg = X.transpose("epoch", "channel", "time_ms").values
    y, groups = np.asarray(y), np.asarray(groups)
    Z = np.column_stack([np.ones(len(groups)), features.loc[groups].values])
    flat = eeg.reshape(len(eeg), -1)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    auc = np.zeros(eeg.shape[2])
    for tr, te in cv.split(flat, y, groups):
        beta = np.linalg.lstsq(Z[tr], flat[tr], rcond=None)[0]
        resid = (flat - Z @ beta).reshape(eeg.shape)
        fold = [(tr, te)]
        for t in range(eeg.shape[2]):
            auc[t] += (
                cross_val_score(clf, resid[:, :, t], y, cv=fold, scoring="roc_auc").mean()
                / n_splits
            )
    return xr.DataArray(auc, dims="time_ms", coords={"time_ms": X.time_ms}, name="auc")


# French names kept as aliases, so that existing notebooks still run.
charger_sujet = load_subject
decoder_temps = decode_time
controle_hasard = chance_control
tracer = plot_curves


# ==========================================================================
# 3. Features of the across-participant analyses  (formerly decoding/features.py)
# ==========================================================================

def lda_cache(data_file, question):
    """Prevent reuse after changing the input, grouped decoder or sklearn version."""
    stat = Path(data_file).stat()
    stamp = f"{stat.st_size}:{stat.st_mtime_ns}:{question}:{sklearn.__version__}"
    digest = hashlib.sha256(
        stamp.encode() + Path(__file__).read_bytes()
    )
    folder = Path("results_all_subjects") / question / digest.hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def matched_images(s, question):
    """Keep one display and one question per image, ordered by image code."""
    name, kind = s["event_name"].values, s["event_type"].values
    codes, resp = s["food_image_code"].values, s["resp_choice"].values
    d_idx = np.flatnonzero((name == "display") & (kind == question))
    c_idx = np.flatnonzero((name == "choice") & (kind == question))
    dc, cc = pd.Series(codes[d_idx]).value_counts(), pd.Series(codes[c_idx]).value_counts()
    keep = sorted(
        set(dc[dc == 1].index)
        & set(cc[cc == 1].index)
        & set(codes[c_idx][np.isin(resp[c_idx], ["Yes", "No"])])
    )
    d_idx = np.array([d_idx[codes[d_idx] == c][0] for c in keep], dtype=int)
    c_idx = np.array([c_idx[codes[c_idx] == c][0] for c in keep], dtype=int)
    y = (resp[c_idx] == "Yes").astype(int)
    return codes, name, keep, d_idx, c_idx, y


def response_locked(choice, rt, slow, epoch_ms, offsets, dtype=float):
    """Align to the first sample at/after choice_rt, retaining missing trials as NaN."""
    press = np.searchsorted(epoch_ms, rt * 1000)
    ok = ~slow & np.isfinite(rt) & (press + offsets[0] >= 0) & (press + offsets[-1] < len(epoch_ms))
    locked = np.full((len(choice), choice.shape[1], len(offsets)), np.nan, dtype=dtype)
    for i in np.flatnonzero(ok):
        locked[i] = choice[i][:, press[i] + offsets]
    valid = {
        "image": np.ones(len(choice), bool),
        "question": np.ones(len(choice), bool),
        "response": ok,
    }
    return locked, valid


def windows(x, times, starts, width):
    """Non-overlapping means on a half-open grid in milliseconds."""
    return np.stack(
        [x[:, :, (times >= a) & (times < a + width)].mean(axis=2) for a in starts], axis=2
    )


def zscore(f, valid, dtype=np.float32):
    """Original participant-wide scaling, including unlabelled test EEG."""
    scaled = (f - np.nanmean(f[valid], axis=0)) / (np.nanstd(f[valid], axis=0) + 1e-12)
    return scaled.astype(dtype, copy=False) if dtype is not None else scaled


def load_final(
    recording,
    *,
    question,
    data_file,
    cache,
    min_per_answer,
    epoch_ms,
    offsets,
    offset_ms,
    starts,
    width,
    occ,
    short,
):
    """Compute ERP, grouped LDA and participant-standardised template features.

    Only the image-locked LDA curves are cached. The expensive part is
    independent of the wider template windows used in the other analyses.
    """
    sub = recording.replace("_task-categorisation", "")
    with xr.open_dataset(data_file) as ds:
        s = ds.sel(recording=recording)
        codes, name, keep, d_idx, c_idx, y = matched_images(s, question)
        if y.sum() < min_per_answer or (1 - y).sum() < min_per_answer:
            return sub, None, f"excluded: {y.sum()} Yes / {(1 - y).sum()} No"
        display = s["data"].isel(epoch=d_idx).values * 1e6
        choice = s["data"].isel(epoch=c_idx).values * 1e6
        rt = s["choice_rt"].values[c_idx]
        slow = s["resp_too_slow"].values[c_idx] == 1
        all_views = np.flatnonzero(
            (name == "display") & np.isin(codes, keep)
        )  # 3 views of each kept image
        views_codes = codes[all_views]
        cached = cache / f"{sub}.npz"
        if not cached.exists():
            clf = make_pipeline(
                StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            )
            answer = dict(zip(keep, y))
            y_views = np.array([answer[c] for c in views_codes])
            X = xr.DataArray(
                s["data"].isel(epoch=all_views).values[:, :, short],
                dims=("epoch", "channel", "time_ms"),
                coords={"time_ms": epoch_ms[short]},
            )
            real = decode_time(X, y_views, views_codes, clf).values
            rng = np.random.default_rng(int(sub[4:]))
            shuffled_answer = dict(zip(keep, rng.permutation(y)))
            shuffled = decode_time(
                X, np.array([shuffled_answer[c] for c in views_codes]), views_codes, clf
            ).values
            tmp = cached.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez(stream, real=real, shuffled=shuffled)
            tmp.replace(cached)
    with np.load(cached, allow_pickle=False) as scores:
        lda = {name: scores[name] for name in ("real", "shuffled")}
    erp = display[:, occ][:, :, short].mean(axis=1)  # (images, time) µV
    locked, valid = response_locked(choice, rt, slow, epoch_ms, offsets, dtype=np.float32)
    feats = {
        "image": windows(display, epoch_ms, starts["image"], width),
        "question": windows(choice, epoch_ms, starts["question"], width),
        "response": windows(locked, offset_ms, starts["response"], width),
    }
    return (
        sub,
        {
            "codes": np.array(keep),
            "y": y,
            "valid": valid,
            "X": {p: zscore(f, valid[p]) for p, f in feats.items()},
            "erp_yes": erp[y == 1].mean(0),
            "erp_no": erp[y == 0].mean(0),
            "lda_real": lda["real"],
            "lda_shuffled": lda["shuffled"],
        },
        f"{y.sum()} Yes / {(1 - y).sum()} No",
    )


# ==========================================================================
# 4. Statistics: AUC and cluster permutation tests  (formerly decoding/statistics.py)
# ==========================================================================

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


# ==========================================================================
# 5. General pattern (template) decoder  (formerly decoding/templates.py)
# ==========================================================================

def pattern(X, y):
    return np.nanmean(X[y == 1], axis=0) - np.nanmean(X[y == 0], axis=0)


def scores(X, template, mask):
    per_window = np.einsum("icw,cw->iw", X, template)
    return np.concatenate([per_window, per_window[:, mask].sum(axis=1, keepdims=True)], axis=1)


class TemplateDecoder:
    """Work with a fixed set of participants, image indices and time windows."""

    def __init__(self, data, images, periods, starts, win):
        self.data = data
        self.subjects = sorted(data)
        self.images = images
        self.periods = periods
        self.starts = starts
        self.win = win
        self.answers = np.full((len(data), len(images)), np.nan)
        for k, s in enumerate(self.subjects):
            self.answers[k, data[s]["img"]] = data[s]["y"]

    def period_mask(self, period):
        w = self.periods[period][1]
        return (self.starts[period] >= w[0][0]) & (self.starts[period] + self.win <= w[-1][1])

    def general_template(self, period, labels, n_train=None, repeats=10, seed=0):
        """New participant + new images. {subject: AUC per window + whole period (last)}, averaged over the folds."""
        mask = self.period_mask(period)
        rng = np.random.default_rng(seed)
        result = {s: [] for s in self.subjects}
        for r in range(repeats):
            for train_img, test_img in KFold(5, shuffle=True, random_state=seed + r).split(
                self.images
            ):
                P = {}
                for s in self.subjects:
                    tr = np.isin(self.data[s]["img"], train_img) & self.data[s]["valid"][period]
                    P[s] = pattern(self.data[s]["X"][period][tr], labels[s][tr])
                total = np.sum(list(P.values()), axis=0)
                for t in self.subjects:
                    if n_train is None:
                        template = (total - P[t]) / (len(self.subjects) - 1)
                    else:
                        others = [s for s in self.subjects if s != t]
                        template = np.mean(
                            [P[s] for s in rng.choice(others, n_train, replace=False)], axis=0
                        )
                    te = np.isin(self.data[t]["img"], test_img) & self.data[t]["valid"][period]
                    result[t].append(
                        auc_columns(
                            labels[t][te], scores(self.data[t]["X"][period][te], template, mask)
                        )
                    )
        return {s: np.nanmean(v, axis=0) for s, v in result.items()}

    def own_template(self, period, labels, repeats=10, seed=0):
        """Learn and test a separate pattern within each participant."""
        mask = self.period_mask(period)
        result = {}
        for s in self.subjects:
            v = np.flatnonzero(self.data[s]["valid"][period])
            X, y = self.data[s]["X"][period][v], labels[s][v]
            aucs = []
            for r in range(repeats):
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(X, y):
                    aucs.append(auc_columns(y[te], scores(X[te], pattern(X[tr], y[tr]), mask)))
            result[s] = np.nanmean(aucs, axis=0)
        return result

    def trial_scores(self, period, labels, image_features=None, repeats=10, seed=0):
        """Average held-out predictions across splits after optional fold-wise visual regression."""
        mask = self.period_mask(period)
        out = {
            s: np.zeros((len(self.data[s]["y"]), len(self.starts[period]) + 1))
            for s in self.subjects
        }
        for r in range(repeats):
            for train_img, test_img in KFold(5, shuffle=True, random_state=seed + r).split(
                self.images
            ):
                P, X_test, test_idx = {}, {}, {}
                for s in self.subjects:
                    X, v, img = (
                        self.data[s]["X"][period],
                        self.data[s]["valid"][period],
                        self.data[s]["img"],
                    )
                    tr, te = np.isin(img, train_img) & v, np.isin(img, test_img) & v
                    if image_features is not None:
                        Z = np.column_stack([np.ones(len(img)), image_features[img]])
                        flat = X.reshape(len(X), -1)
                        beta = np.linalg.lstsq(Z[tr], flat[tr], rcond=None)[0]
                        X = (flat - Z @ beta).reshape(X.shape)
                    P[s] = pattern(X[tr], labels[s][tr])
                    X_test[s], test_idx[s] = X[te], np.flatnonzero(te)
                total = np.sum(list(P.values()), axis=0)
                for t in self.subjects:
                    out[t][test_idx[t]] += (
                        scores(X_test[t], (total - P[t]) / (len(self.subjects) - 1), mask) / repeats
                    )
        for s in self.subjects:
            out[s][~self.data[s]["valid"][period]] = np.nan
        return out

    def consensus_of(self, k):
        return np.nanmean(np.delete(self.answers, k, axis=0), axis=0)[
            self.data[self.subjects[k]]["img"]
        ]

    def evaluate(self, sc, labels, period):
        """Return AUCs for all and disagreement trials, EEG coefficients and counts."""
        all_auc, dis_auc, coef, n_dis = [], [], [], []
        for k, s in enumerate(self.subjects):
            v = self.data[s]["valid"][period]
            y, x, c = labels[s][v], sc[s][v], self.consensus_of(k)[v]
            all_auc.append(auc_columns(y, x))
            dis = ((y == 1) != (c > 0.5)) & (c != 0.5)
            n_dis.append(dis.sum())
            dis_auc.append(
                auc_columns(y[dis], x[dis]) if dis.sum() >= 4 else np.full(x.shape[1], np.nan)
            )
            lc = np.log(np.clip(c, 0.02, 0.98) / (1 - np.clip(c, 0.02, 0.98)))
            e = x[:, -1]
            Z = np.column_stack([(lc - lc.mean()) / lc.std(), (e - e.mean()) / (e.std() + 1e-12)])
            coef.append(LogisticRegression(C=1e6, max_iter=1000).fit(Z, y).coef_[0, 1])
        return np.array(all_auc), np.array(dis_auc), np.array(coef), np.array(n_dis)


# ==========================================================================
# 6. Figures of the three final notebooks  (formerly decoding/figures.py)
# ==========================================================================

def plot_erp(name, short_ms, erp_yes, erp_no, erp_diff, erp_clusters):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for data, label, colour in [(erp_yes, "Yes", "#2a78d6"), (erp_no, "No", "#d6852a")]:
        m, se = data.mean(0), data.std(0, ddof=1) / np.sqrt(len(data))
        axes[0].plot(short_ms, m, color=colour, label=label)
        axes[0].fill_between(short_ms, m - se, m + se, color=colour, alpha=0.2)
    m, se = erp_diff.mean(0), erp_diff.std(0, ddof=1) / np.sqrt(len(erp_diff))
    axes[1].plot(short_ms, m, color="black", label="Yes − No")
    axes[1].fill_between(short_ms, m - se, m + se, color="grey", alpha=0.3)
    shade(axes[1], erp_clusters)
    axes[0].set_title(
        f"Occipital ERP, group mean ± SE (n = {len(erp_yes)})", loc="left", fontsize=10
    )
    axes[1].set_title("Difference wave (pink: significant cluster)", loc="left", fontsize=10)
    for ax in axes:
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.axvline(0, color="#52514e", lw=0.8, ls="--")
        ax.set_xlabel("time from image onset (ms)")
        ax.set_ylabel("µV")
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"figures/{name}_final_1_erp.png", dpi=130)
    plt.show()
    plt.close(fig)


def plot_lda(name, short_ms, lda_real, lda_shuf, lda_clusters):
    fig, ax = plt.subplots(figsize=(10, 4))
    for curves, label, colour in [
        (lda_real, "real answers", "#2a78d6"),
        (lda_shuf, "shuffled answers", "#8e5bd6"),
    ]:
        m, se = curves.mean(0), curves.std(0, ddof=1) / np.sqrt(len(curves))
        ax.plot(short_ms, m, color=colour, lw=1.3, label=label)
        ax.fill_between(short_ms, m - se, m + se, color=colour, alpha=0.2)
    shade(ax, lda_clusters)
    ax.axhline(0.5, color="#52514e", lw=0.8, ls="--")
    ax.axvline(0, color="#52514e", lw=0.8)
    ax.set_xlabel("time from image onset (ms)")
    ax.set_ylabel("AUC (mean ± SE)")
    ax.set_title(
        f"LDA per participant and time point, n = {len(lda_real)} (pink: significant cluster)",
        loc="left",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"figures/{name}_final_2_lda.png", dpi=130)
    plt.show()
    plt.close(fig)


XLABEL = {
    "image": "time from image onset (ms)",
    "question": "time from question onset (ms)",
    "response": "time from key press (ms)",
}


def plot_templates(name, periods, methods, res, centres, template_clusters):
    fig, axes = plt.subplots(2, 3, figsize=(17, 7), sharey=True)
    for row, method in enumerate(methods):
        for col, period in enumerate(periods):
            ax = axes[row, col]
            for lab, colour in [("real", "#2a78d6"), ("shuffled", "#8e5bd6")]:
                z = res[(period, method, lab)][:, :-1]
                m, se = z.mean(0), z.std(0, ddof=1) / np.sqrt(len(z))
                ax.plot(centres[period], m, color=colour, lw=1.3, label=f"{lab} answers")
                ax.fill_between(centres[period], m - se, m + se, color=colour, alpha=0.2)
            shade(ax, template_clusters[(period, method)])
            ax.axhline(0.5, color="#52514e", lw=0.8, ls="--")
            ax.axvline(0, color="#52514e", lw=0.8)
            ax.set_title(f"{period} — {method} pattern", loc="left", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 1:
                ax.set_xlabel(XLABEL[period])
        axes[row, 0].set_ylabel("AUC (mean ± SE)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        f"{name}: general pattern (other participants) vs own pattern, n = {len(res[('image', 'general', 'real')])} (pink: significant cluster)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(f"figures/{name}_final_3_template.png", dpi=130)
    plt.show()
    plt.close(fig)


def plot_learning_curve(name, curve, k, periods):
    fig, ax = plt.subplots(figsize=(7, 4))
    for period, colour in zip(periods, ["#2a78d6", "#2a9d5c", "#d6852a"]):
        c = curve[curve.period == period]
        ax.errorbar(c.k, c.AUC, yerr=c.SE, marker="o", color=colour, label=period, capsize=3)
    ax.axhline(0.5, color="#52514e", lw=0.8, ls="--")
    ax.axvline(5, color="#c3c2b7", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xticks(k, [str(k) for k in k])
    ax.set_xlabel("number of participants the general pattern is learnt from")
    ax.set_ylabel("AUC on a new participant")
    ax.set_title(
        f"{name}: learning curve (dotted: our first 6 participants)", loc="left", fontsize=10
    )
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"figures/{name}_final_3_learning_curve.png", dpi=130)
    plt.show()
    plt.close(fig)


def plot_controls(name, periods, evaluation, centres, control_clusters):
    fig, axes = plt.subplots(2, 3, figsize=(17, 7), sharey="row")
    for col, period in enumerate(periods):
        for row, (kind, idx) in enumerate([("all", 0), ("disagreement", 1)]):
            ax = axes[row, col]
            for control, colour, ls in [(False, "#2a78d6", "-"), (True, "#0b3d91", "--")]:
                z = evaluation[(period, control, "real")][idx][:, :-1]
                z = z[~np.isnan(z).any(axis=1)]
                m, se = z.mean(0), z.std(0, ddof=1) / np.sqrt(len(z))
                ax.plot(
                    centres[period],
                    m,
                    color=colour,
                    ls=ls,
                    lw=1.3,
                    label="visual control" if control else "no control",
                )
                ax.fill_between(centres[period], m - se, m + se, color=colour, alpha=0.12)
            shade(ax, control_clusters[(period, True, kind)])
            ax.axhline(0.5, color="#52514e", lw=0.8, ls=":")
            ax.axvline(0, color="#52514e", lw=0.8)
            ax.set_title(f"{period} — {kind} trials", loc="left", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(fontsize=7)
            if row == 1:
                ax.set_xlabel(XLABEL[period])
        axes[0, 0].set_ylabel("AUC, all trials")
        axes[1, 0].set_ylabel("AUC, disagreement trials")
    fig.suptitle(
        f"{name}: general pattern after the controls (pink: significant cluster with the visual control)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(f"figures/{name}_final_4_controls.png", dpi=130)
    plt.show()
    plt.close(fig)
