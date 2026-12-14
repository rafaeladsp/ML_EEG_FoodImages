"""Optional reconstruction of native epochs from BIDS. The input tree stays read-only."""

import argparse
import shutil
from pathlib import Path

import pandas as pd


def stage_bids(source, destination):
    """Build a fresh working copy, omitting split recordings and missing events."""
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if destination.is_relative_to(source):
        raise ValueError("The working copy must be outside the input tree.")
    participants = pd.read_csv(source / "participants.tsv", sep="\t")
    excluded = set()
    for path in source.glob("sub-*"):
        if path.is_dir() and (
            path.name == "sub-105" or not any((path / "eeg").glob("*events.tsv"))
        ):
            excluded.add(path.name)

    def skip_excluded(folder, names):
        return excluded if Path(folder) == source else set()

    # copytree refuses to merge into an existing directory. All TSV edits below
    # affect only the new copy, including when the source contains symlinks.
    shutil.copytree(source, destination, ignore=skip_excluded)
    keep = ~participants["participant_id"].isin(excluded)
    participants.loc[keep].to_csv(destination / "participants.tsv", sep="\t", index=False)
    for path in destination.rglob("*.tsv"):
        is_event = path.name.endswith("_events.tsv")
        frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        duplicate = "trial_type.1" in frame
        if duplicate:
            frame = frame.rename(columns={"trial_type": "event_type", "trial_type.1": "trial_type"})
        if is_event:
            frame = frame.replace(r"^\s*$", "n/a", regex=True)
        if duplicate or is_event:
            frame.to_csv(path, sep="\t", index=False)
    print(f"Kept {keep.sum()} participants. Excluded {sorted(excluded)}")
    return destination


def mypreprocessing(data, montage, events, verbose, preprocessing_kwargs):
    """HMP callback for filtering, channel selection, resampling and GEDAI."""
    from mne.channels import make_standard_montage

    data.load_data()
    # Set the reference
    data = data.set_eeg_reference(preprocessing_kwargs["reference"])
    # Filter the data
    data = data.filter(
        h_freq=preprocessing_kwargs["lowpass"], l_freq=preprocessing_kwargs["highpass"]
    )
    data = data.pick_channels(preprocessing_kwargs["pick_channels"])
    # Set montage manually
    montage = make_standard_montage("biosemi64")
    data.set_montage(montage)

    data, events = data.resample(preprocessing_kwargs["sfreq"], events=events)

    # Applying GEDAI artifact cleaning
    from gedai import Gedai

    gedai = Gedai()
    gedai.fit_raw(
        data,
        verbose=True,
    )
    data = gedai.transform_raw(data, verbose=False)
    return data, events


PREPROCESSING = dict(
    sfreq=256,
    lowpass=40,
    highpass=0.5,
    reference="average",
    pick_channels=[
        "Fp1",
        "AF7",
        "AF3",
        "F1",
        "F3",
        "F5",
        "F7",
        "FT7",
        "FC5",
        "FC3",
        "FC1",
        "C1",
        "C3",
        "C5",
        "T7",
        "TP7",
        "CP5",
        "CP3",
        "CP1",
        "P1",
        "P3",
        "P5",
        "P7",
        "P9",
        "PO7",
        "PO3",
        "O1",
        "Iz",
        "Oz",
        "POz",
        "Pz",
        "CPz",
        "Fpz",
        "Fp2",
        "AF8",
        "AF4",
        "AFz",
        "Fz",
        "F2",
        "F4",
        "F6",
        "F8",
        "FT8",
        "FC6",
        "FC4",
        "FC2",
        "FCz",
        "Cz",
        "C2",
        "C4",
        "C6",
        "T8",
        "TP8",
        "CP6",
        "CP4",
        "CP2",
        "P2",
        "P4",
        "P6",
        "P8",
        "P10",
        "PO8",
        "PO4",
        "O2",
    ],
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bids", type=Path, required=True, help="Original BIDS folder containing participants.tsv"
    )
    parser.add_argument(
        "--work", type=Path, required=True, help="New folder for the filtered BIDS copy"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New folder for native epochs and info.fif"
    )
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.bids.resolve()) or args.out.exists():
        parser.error("--out must be a new directory outside --bids")
    if args.out.resolve().is_relative_to(args.work.resolve()):
        parser.error("Keep the output folder outside the staged BIDS copy")
    import hmp

    root = stage_bids(args.bids, args.work)
    args.out.mkdir(parents=True, exist_ok=False)
    epoch_data, info = hmp.io.read_bids_raw(
        bids_kwargs=dict(root=str(root), datatypes=["eeg"], tasks=["categorisation"]),
        epoching_kwargs=dict(tmin=-0.25, tmax=2.5),
        preprocessing_kwargs=PREPROCESSING,
        centering_id={"stimulus/choice": 253, "stimulus/display": 252},
        event_id={"response/left": 234, "response/right": 235},
        montage="biosemi64",
        preprocessing_fn=mypreprocessing,
        cpus=1,
        verbose=True,
    )
    epoch_data.to_netcdf(args.out / "epoch_data.nc")
    info.save(args.out / "info.fif")


if __name__ == "__main__":
    main()
