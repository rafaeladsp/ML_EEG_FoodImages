"""Recover when HMP event 3 occurs in each analysed trial (timing quoted in the report).

The lab's export (FOODEEG_HMP3) centres every question epoch on HMP event 3
but does not store the time of that event. Each exported segment is a copy of
the native question epoch shifted by that time, so the time is recovered as
the unique shift at which the segment equals the native EEG. The trials are
those analysed by the alignment comparisons (see load_pair). The script
writes one row per trial and a summary: number of matched trials and mean time
of HMP 3 after image onset, after question onset and before the key press.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT.parents[1]))
from hmp_analyses.alignment_comparison.matched import (
    arguments,
    inclusion_status,
    load_pair,
    run_subjects,
)


def event_sample(native, segment, relative, first, rtol=1e-5):
    """Sample of the event relative to question onset, or None without a unique match.

    native: (channel, time) question epoch, whose first sample is `first`.
    segment: (channel, len(relative)) exported window; relative[j] is the
    position of column j relative to the event, in samples. Columns that are
    not finite (padding outside the epoch) are ignored.
    """
    columns = np.isfinite(segment).all(axis=0)
    if not columns.any():
        return None
    seg, rel = segment[:, columns], np.asarray(relative)[columns]
    tolerance = rtol * np.abs(seg).max()
    # Event samples whose whole window lies inside the native epoch.
    lags = np.arange(first - rel.min(), first + native.shape[1] - rel.max())
    if len(lags) == 0:
        return None
    index = lags[:, None] + rel[None, :] - first
    channel = int(np.argmax(np.abs(seg).max(axis=1)))
    error = np.abs(native[channel][index] - seg[channel]).max(axis=1)
    matches = [
        int(k)
        for k in lags[error <= tolerance]
        if np.abs(native[:, k + rel - first] - seg).max() <= tolerance
    ]
    return matches[0] if len(matches) == 1 else None


def trial_times(subject, native_path, hmp_path):
    """One row per analysed trial: whether it was matched and the HMP 3 times in ms."""
    *_, meta = load_pair(native_path, hmp_path, subject)
    if inclusion_status(meta) != "ok":
        return []
    epochs = meta["epochs"]
    with xr.open_dataset(native_path, engine="netcdf4") as n, xr.open_dataset(
        hmp_path, engine="netcdf4"
    ) as h:
        sf = float(n.attrs["sfreq"])
        first = int(n["sample"].values[0])
        relative = np.rint(h["sample"].values).astype(np.intp)
        ns = n.sel(recording=subject)
        question = ns.sel(epoch=epochs)
        native = question.data.transpose("epoch", "channel", "sample").values
        segments = (
            h.sel(recording=subject, epoch=epochs)
            .data.transpose("epoch", "channel", "sample")
            .values
        )
        display = ns.event_name.values == "display"
        image_onset = dict(zip(ns.trial_total.values[display], ns.onset.values[display]))
        rows = []
        for i, epoch in enumerate(epochs):
            k = event_sample(native[i], segments[i], relative, first)
            t = np.nan if k is None else k / sf  # seconds after question onset
            gap = question.onset.values[i] - image_onset[question.trial_total.values[i]]
            rows.append(
                dict(
                    subject=subject,
                    epoch=int(epoch),
                    matched=k is not None,
                    after_image_ms=1000 * (gap + t),
                    after_question_ms=1000 * t,
                    before_press_ms=1000 * (question.response_time.values[i] - t),
                )
            )
    return rows


def main():
    args = arguments(ROOT, __doc__)
    results = run_subjects(trial_times, args.subjects, args.workers, args.native, args.hmp)
    trials = pd.DataFrame([row for rows in results for row in rows])
    trials.to_csv(args.out / "hmp3_timing_trials.csv", index=False, float_format="%.2f")
    matched = trials[trials.matched]
    summary = pd.DataFrame(
        [
            dict(
                analysed_trials=len(trials),
                matched_trials=len(matched),
                mean_after_image_s=matched.after_image_ms.mean() / 1000,
                mean_after_question_ms=matched.after_question_ms.mean(),
                mean_before_press_ms=matched.before_press_ms.mean(),
            )
        ]
    )
    summary.to_csv(args.out / "hmp3_timing_summary.csv", index=False, float_format="%.3f")
    s = summary.iloc[0]
    print(
        f"HMP 3 timing recovered for {s.matched_trials} of {s.analysed_trials} trials: "
        f"{s.mean_after_image_s:.2f} s after image onset, "
        f"{s.mean_after_question_ms:.0f} ms after question onset, "
        f"{s.mean_before_press_ms:.0f} ms before the key press.",
        flush=True,
    )


if __name__ == "__main__":
    main()
