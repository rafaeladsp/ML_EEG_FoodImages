"""Reproduce the original Healthy? HMP event-3 analysis with resumable per-person fits."""

import argparse
import json
import os
import sys
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import xarray as xr
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT.parents[1]))
from hmp_analyses.alignment_comparison import lda
from hmp_analyses.alignment_comparison.matched import (
    BIN_SIZE,
    MIN_PER_CLASS,
    fingerprint,
    input_stamp,
    positive_int,
    run_subjects,
)
from tools import hmp_file


def decode(name, data, cache_dir, key, n_bins):
    """Reject nonfinite full epochs before trimming the incomplete last bin."""
    target = cache_dir / f"{name}_3.npz"
    if target.exists():
        try:
            with np.load(target, allow_pickle=False) as saved:
                if saved["key"].item() == key:
                    curve = saved["auc_time"]
                    if curve.shape == (n_bins,) and np.all((curve >= 0) & (curve <= 1)):
                        return name, curve
        except (BadZipFile, OSError, ValueError, KeyError, EOFError):
            pass

    with xr.open_dataset(data, engine="netcdf4") as ds:
        subject = ds.sel(recording=name)
        mask = (
            (subject.event_name.values == "choice")
            & (subject.event_type.values == "health")
            & np.isin(subject.resp_choice.values, ["Yes", "No"])
        )
        trials = subject.isel(epoch=np.flatnonzero(mask))
        eeg = trials["data"].transpose("epoch", "channel", "sample").values * 1e6
        keep = np.isfinite(eeg).all(axis=(1, 2))
        labels = (trials.resp_choice.values[keep] == "Yes").astype(int)
        images = trials.food_image_code.values[keep]
    n_yes = int(labels.sum())
    n_no = len(labels) - n_yes
    if min(n_yes, n_no) < MIN_PER_CLASS:
        return name, None
    features = (
        eeg[keep, :, : n_bins * BIN_SIZE]
        .reshape(len(labels), eeg.shape[1], n_bins, BIN_SIZE)
        .mean(axis=-1)
    )
    curve = np.array(lda.lda_curves({"hmp3": features}, labels, images)["hmp3"])
    if not np.isfinite(curve).all():
        raise ValueError(f"{name}: nonfinite AUC")
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez(handle, key=key, auc_time=curve, n_h=n_yes, n_u=n_no)
    tmp.replace(target)
    return name, curve


def plot_group(out, times, curves):
    """Save mean AUC and between-participant SEM for each five-sample bin."""
    mean = curves.mean(axis=0)
    sem = (
        curves.std(axis=0, ddof=1) / np.sqrt(len(curves))
        if len(curves) > 1
        else np.zeros_like(mean)
    )
    np.savetxt(
        out / "hmp_event3_group.csv",
        np.column_stack([times, mean, sem]),
        delimiter=",",
        header="time_ms,mean_auc,sem_auc",
        comments="",
        fmt="%.6f",
    )
    fig = Figure(figsize=(9, 4))
    ax = fig.subplots()
    ax.plot(times, mean, color="black")
    ax.fill_between(times, mean - sem, mean + sem, color="gray", alpha=0.3)
    ax.axhline(0.5, color="gray", ls="--")
    ax.axvline(0, color="gray", ls="--")
    ax.set(
        title=f"Healthy? — HMP event 3 (n={len(curves)})",
        xlabel="Time from HMP event 3 (ms)",
        ylabel="AUC",
    )
    fig.tight_layout()
    fig.savefig(out / "decoding_hmp_event3.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hmp", help="Event-3 NetCDF file (default FOODEEG_HMP3)")
    parser.add_argument(
        "--out", type=Path, help="Output folder for plots, status and restart files"
    )
    parser.add_argument("--subjects", type=positive_int, help="Use the first N recordings")
    parser.add_argument(
        "--workers", type=positive_int, default=os.environ.get("SLURM_CPUS_PER_TASK", "1")
    )
    args = parser.parse_args()
    try:
        data = hmp_file(args.hmp)
    except FileNotFoundError as error:
        parser.error(str(error))
    out = args.out or ROOT / ("plots_smoke" if args.subjects else "plots")
    cache_dir = out / "cache"
    cache_dir.mkdir(exist_ok=True, parents=True)
    with xr.open_dataset(data, engine="netcdf4") as ds:
        names = list(map(str, ds.recording.values))
        times = ds["sample"].values / float(ds.attrs["sfreq"]) * 1000
    if args.subjects and args.subjects > len(names):
        parser.error(f"Only {len(names)} recordings available.")
    names = names[: args.subjects]
    n_bins = len(times) // BIN_SIZE
    centres = times[: n_bins * BIN_SIZE].reshape(n_bins, BIN_SIZE).mean(axis=1)
    stamp = input_stamp([data], __file__, lda.__file__)
    results = run_subjects(decode, names, args.workers, data, cache_dir, fingerprint(stamp), n_bins)
    included = {name: curve for name, curve in results if curve is not None}
    if not included:
        raise ValueError("No eligible participants")
    plot_group(out, centres, np.stack(list(included.values())))
    status = dict(
        total=len(names),
        included=list(included),
        failed=[],
        **stamp,
        protocol="HMP 3, health only, complete epochs, 5-sample bins, fold-wise scaling and shrinkage LDA",
    )
    (out / "resume_status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(f"FINISHED: {len(included)} participants included in plot", flush=True)


if __name__ == "__main__":
    main()
