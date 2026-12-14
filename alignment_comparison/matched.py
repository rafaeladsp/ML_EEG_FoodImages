"""Read matched epochs and enforce the common HMP comparison protocol."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import xarray as xr

from project_paths import hmp_file, native_file

LABELS = ("prompt", "response", "hmp3")
N_BINS, BIN_SIZE = 38, 5
N_SAMPLES = N_BINS * BIN_SIZE
MIN_PER_CLASS = 10
N_FOLDS = 5


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def arguments(root, description, *, general=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--native", help="Native epoch_data.nc (default FOODEEG_NATIVE)")
    parser.add_argument("--hmp", help="Event-3 epoch_data_3.nc (default FOODEEG_HMP3)")
    parser.add_argument("--out", type=Path, help="Output directory, including restart caches")
    parser.add_argument(
        "--subjects", type=positive_int, help="Use the first N recordings for a quick check"
    )
    parser.add_argument(
        "--workers", type=positive_int, default=1, help="Processes for independent recordings"
    )
    if general:
        parser.add_argument(
            "--repeats", type=positive_int, default=10, help="Number of five-fold image splits"
        )
    args = parser.parse_args()
    partial = args.subjects is not None or getattr(args, "repeats", 10) != 10
    args.out = (args.out or root / ("results_smoke" if partial else "results")).expanduser()
    try:
        args.native, args.hmp = native_file(args.native), hmp_file(args.hmp)
    except FileNotFoundError as error:
        parser.error(str(error))
    with xr.open_dataset(args.hmp, engine="netcdf4") as ds:
        names = list(map(str, ds.recording.values))
    if args.subjects and args.subjects > len(names):
        parser.error(f"Only {len(names)} recordings available.")
    args.subjects = names[: args.subjects]
    if general and len(args.subjects) < 3:
        parser.error("General decoding requires at least three participants.")
    args.out.mkdir(parents=True, exist_ok=True)
    return args


def input_stamp(inputs, *modules):
    """Fingerprint exact sources and input metadata without hashing gigabytes of EEG."""
    files = [Path(__file__), *map(Path, modules)]
    return {
        "code": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "inputs": [{"size": f.stat().st_size, "mtime": f.stat().st_mtime_ns} for f in inputs],
    }


def fingerprint(stamp):
    return hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()


def run_subjects(task, subjects, workers, *args):
    """Report completion immediately but keep the recording order for seeded statistics."""
    if workers == 1:
        results = []
        for i, subject in enumerate(subjects, 1):
            results.append(task(subject, *args))
            print(f"{i}/{len(subjects)}: {subject}", flush=True)
        return results
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(task, subject, *args): subject for subject in subjects}
        for i, future in enumerate(as_completed(futures), 1):
            subject = futures[future]
            results[subject] = future.result()
            print(f"{i}/{len(subjects)}: {subject}", flush=True)
    return [results[subject] for subject in subjects]


def inclusion_status(meta):
    return (
        "ok"
        if min(meta["n_yes"], meta["n_no"]) >= MIN_PER_CLASS
        else f"excluded_minority_below_{MIN_PER_CLASS}"
    )


def load_pair(native_path, hmp_path, subject):
    """Return matched µV arrays (trial, channel, bin), labels, images, bin centres and counts.

    In the native file 'choice' marks question onset. Response time is the
    sample-quantised delay from that onset. HMP epochs retain native epoch IDs.
    """
    with xr.open_dataset(native_path, engine="netcdf4") as n, xr.open_dataset(
        hmp_path, engine="netcdf4"
    ) as h:
        ns = n.sel(recording=subject)
        hs = h.sel(recording=subject)
        if not np.array_equal(n.channel.values, h.channel.values):
            raise ValueError("Channel mismatch")
        sf = float(n.attrs["sfreq"])
        if sf != float(h.attrs["sfreq"]):
            raise ValueError("Sample rate mismatch")
        mask = (
            (hs.event_name.values == "choice")
            & (hs.event_type.values == "health")
            & np.isin(hs.resp_choice.values, ["Yes", "No"])
        )
        hs = hs.isel(epoch=np.flatnonzero(mask))
        ns = ns.sel(epoch=hs.epoch)
        for key in ["food_image_code", "resp_choice", "event_type", "trial_total"]:
            if not np.array_equal(ns[key].values, hs[key].values):
                raise ValueError(f"Trial metadata mismatch: {key}")
        if not np.all(ns.event_name.values == "choice"):
            raise ValueError("Expected native question epochs")
        # Exactly the HMP notebook grid: first 190 samples, 38 adjacent 5-point bins.
        relative = h["sample"].values[:N_SAMPLES]
        if not np.array_equal(relative, np.arange(-64, -64 + N_SAMPLES)):
            raise ValueError("Unexpected HMP time grid")
        offsets = np.rint(relative).astype(int)
        Xh = hs.data.transpose("epoch", "channel", "sample").values[:, :, :N_SAMPLES]
        raw = ns.data.transpose("epoch", "channel", "sample").values
        first = int(n["sample"].values[0])
        rt = ns.response_time.values.astype(float) * sf
        if np.any(np.isfinite(rt) & (abs(rt - np.rint(rt)) > 1e-5)):
            raise ValueError("Response time not on sample grid")
        shift = np.where(np.isfinite(rt), np.rint(rt), 0).astype(int)
        if not np.array_equal(n["sample"].values, np.arange(first, first + raw.shape[-1])):
            raise ValueError("Native sample coordinates must be consecutive integers")
        if offsets[0] < first or offsets[-1] >= first + raw.shape[-1]:
            raise ValueError("Question window falls outside native epochs")
        prompt_indices = offsets - first
        response_indices = shift[:, None] + offsets[None, :] - first
        bounds = (
            np.isfinite(rt)
            & (response_indices.min(axis=1) >= 0)
            & (response_indices.max(axis=1) < raw.shape[-1])
        )
        Xp = raw[:, :, prompt_indices]
        # Clip only for safe indexing. The bounds mask discards truncated trials.
        safe = np.clip(response_indices, 0, raw.shape[-1] - 1)
        Xr = np.take_along_axis(raw, safe[:, None, :], axis=-1)
        finite = (
            np.isfinite(Xh).all(axis=(1, 2))
            & np.isfinite(Xp).all(axis=(1, 2))
            & np.isfinite(Xr).all(axis=(1, 2))
        )
        keep = bounds & finite
        y = (hs.resp_choice.values == "Yes").astype(int)[keep]
        groups = hs.food_image_code.values[keep].astype(str)
        if np.isin(groups, ["", "None", "nan"]).any():
            raise ValueError(f"{subject}: missing image identifier")
        if len(np.unique(groups)) != len(groups):
            raise ValueError("Duplicate health image")
        metadata = dict(
            subject=subject,
            n_initial=len(hs.epoch),
            n_matched=int(keep.sum()),
            n_bad_response_bounds=int((~bounds).sum()),
            n_nonfinite=int((~finite).sum()),
            n_yes=int(y.sum()),
            n_no=int((1 - y).sum()),
            epochs=hs.epoch.values[keep].tolist(),
            images=groups.tolist(),
        )
        arrays = [
            x[keep].reshape(keep.sum(), raw.shape[1], N_BINS, BIN_SIZE).mean(axis=-1) * 1e6
            for x in [Xp, Xr, Xh]
        ]
        times = (relative / sf * 1000).reshape(N_BINS, BIN_SIZE).mean(axis=1)
        return arrays, y, groups, times, metadata
