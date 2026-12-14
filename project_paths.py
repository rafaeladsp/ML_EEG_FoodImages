"""Resolve local FOODEEG files without embedding a contributor's account or home path."""

import os
from pathlib import Path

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
            ROOT / "food_prof/estimation_files/epoch_data.nc",
            Path.home() / "Downloads/epoch_data.nc",
        ],
    )


def hmp_file(path=None):
    """Lab-provided event-3 export, separate from the native recording."""
    name = "event_wise_activity/epoch_data_3.nc"
    return _resolve(path, "FOODEEG_HMP3", [ROOT / "food_prof" / name, ROOT / name])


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
