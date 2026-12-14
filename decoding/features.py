"""Image matching, response locking and grouped LDA for the original template analyses."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xarray as xr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import outils
from outils import decode_time


def lda_cache(data_file, question):
    """Prevent reuse after changing the input, grouped decoder or sklearn version."""
    stat = Path(data_file).stat()
    stamp = f"{stat.st_size}:{stat.st_mtime_ns}:{question}:{sklearn.__version__}"
    digest = hashlib.sha256(
        stamp.encode() + Path(__file__).read_bytes() + Path(outils.__file__).read_bytes()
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
