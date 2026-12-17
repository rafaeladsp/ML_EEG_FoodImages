"""Small scientific regression checks. No participant data or network required."""

import runpy
import unittest
from pathlib import Path
from unittest import mock
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import roc_auc_score

from hmp_analyses.alignment_comparison.hmp3_timing import trial_times
from hmp_analyses.alignment_comparison.matched import load_pair
from hmp_analyses.general_hmp.run_general import fold_auc, template_fold
from preprocessing_checks.run_checks import folds

ROOT = Path(__file__).resolve().parents[1]


class DecodingTests(unittest.TestCase):
    def test_held_out_eeg_labels_and_images_cannot_train_template(self):
        rng = np.random.default_rng(49)
        images = np.arange(12)
        data = [dict(subject=i, images=images, X=rng.normal(size=(3, 12, 4, 5))) for i in range(4)]
        labels = [np.tile([0, 1], 6) for _ in data]

        def predict_target():
            return template_fold(data, images[:8], images[8:], labels)[0][1]

        prediction = predict_target()
        labels[0] = 1 - labels[0]
        data[0]["X"][:, :8] += 10
        for source in data[1:]:
            source["X"][:, 8:] += 20
        np.testing.assert_allclose(prediction, predict_target(), atol=1e-11, rtol=0)
        data[0]["X"][:, 8:] += 1
        self.assertFalse(np.allclose(prediction, predict_target()))

    def test_auc_accepts_ties_and_skips_undefined_folds(self):
        y = np.array([1, 0, 0, 1, 0])
        x = np.random.default_rng(9).integers(0, 3, (3, 5, 4))
        expected = [[roc_auc_score(y, column) for column in series.T] for series in x]
        np.testing.assert_allclose(fold_auc(y, x), expected)
        self.assertIsNone(fold_auc(np.zeros_like(y), x))

    def test_all_three_views_stay_together(self):
        images = np.repeat(np.arange(20), 3)
        splits = folds(images % 2, images)
        self.assertEqual(len(splits), 5)
        for train, test in splits:
            self.assertFalse(set(images[train]) & set(images[test]))
        np.testing.assert_array_equal(
            np.sum([test for _, test in splits], axis=0), np.ones(len(images))
        )

    def test_matching_uses_epoch_ids_and_discards_invalid_windows(self):
        # Native columns are a linear ramp in microvolts. A 10-sample
        # response shift must move every response bin by exactly 10 µV.
        epoch_ids = [3, 5, 7, 9]
        times = np.arange(-64, 160)
        coords = {"recording": ["test"], "epoch": epoch_ids, "channel": ["Oz"], "sample": times}
        ds = xr.Dataset(coords=coords, attrs={"sfreq": 256})
        fields = dict(
            event_name=["choice"] * 4,
            event_type=["health"] * 4,
            food_image_code=list("abcd"),
            trial_total=epoch_ids,
            resp_choice=["Yes", "No", "Yes", "No"],
            response_time=np.array([10, 10, 60, 10]) / 256,
        )
        for field, values in fields.items():
            ds[field] = (("recording", "epoch"), np.array([values]))
        ds["data"] = (
            ("recording", "epoch", "channel", "sample"),
            np.tile(times * 1e-6, (1, 4, 1, 1)),
        )
        hmp = ds.sel(epoch=[9, 7, 5, 3]).isel(sample=slice(193)).copy(deep=True)
        hmp["data"].values[0, 0, 0, 3] = np.nan
        with TemporaryDirectory() as directory:
            native, event = Path(directory) / "native.nc", Path(directory) / "hmp.nc"
            ds.to_netcdf(native)
            hmp.to_netcdf(event)
            (prompt, response, _), y, images, centres, meta = load_pair(native, event, "test")
            self.assertEqual(meta["epochs"], [5, 3])
            self.assertEqual(images.tolist(), ["b", "a"])
            self.assertEqual(y.tolist(), [0, 1])
            np.testing.assert_allclose(response - prompt, 10)
            np.testing.assert_allclose(centres[[0, -1]], [-242.1875, 480.46875])
            hmp["trial_total"].values[0, 2] = 999
            hmp.to_netcdf(event)
            with self.assertRaisesRegex(ValueError, "metadata mismatch"):
                load_pair(native, event, "test")

    def test_hmp3_timing_recovers_known_event_times(self):
        # Three trials, each an image epoch followed by a question epoch. The
        # "export" copies each question epoch around a known event sample;
        # the third copy is altered, so it must not be matched.
        rng = np.random.default_rng(0)
        samples = np.arange(-64, 300)
        epochs = [0, 1, 2, 3, 4, 5]
        ds = xr.Dataset(
            coords={"recording": ["test"], "epoch": epochs, "channel": ["Oz", "Pz"], "sample": samples},
            attrs={"sfreq": 256},
        )
        question = [False, True] * 3
        fields = dict(
            event_name=["display", "choice"] * 3,
            event_type=["health"] * 6,
            food_image_code=list("aabbcc"),
            trial_total=[1, 1, 2, 2, 3, 3],
            resp_choice=["Yes", "Yes", "No", "No", "Yes", "Yes"],
            onset=[10.0, 12.0, 20.0, 22.1, 30.0, 32.0],
            response_time=np.where(question, np.repeat([100, 120, 150], 2), np.nan) / 256,
        )
        for field, values in fields.items():
            ds[field] = (("recording", "epoch"), np.array([values]))
        ds["data"] = (
            ("recording", "epoch", "channel", "sample"),
            rng.normal(scale=1e-5, size=(1, 6, 2, len(samples))).astype(np.float32),
        )
        relative = np.arange(-64, 126)
        events = {1: 40, 3: 70, 5: 10}
        hmp = ds.sel(epoch=[1, 3, 5]).isel(sample=slice(len(relative))).copy(deep=True)
        hmp = hmp.assign_coords(sample=relative)
        for i, (epoch, k) in enumerate(events.items()):
            window = ds["data"].sel(epoch=epoch).sel(sample=k + relative).values
            hmp["data"].values[:, i] = window
        hmp["data"].values[:, 2] += 1e-6
        with TemporaryDirectory() as directory:
            native, event = Path(directory) / "native.nc", Path(directory) / "hmp.nc"
            ds.to_netcdf(native)
            hmp.to_netcdf(event)
            # Three trials cannot meet the 10 Yes / 10 No inclusion rule; bypass it here.
            with mock.patch(
                "hmp_analyses.alignment_comparison.hmp3_timing.inclusion_status", return_value="ok"
            ):
                rows = pd.DataFrame(trial_times("test", native, event))
        self.assertEqual(rows.matched.tolist(), [True, True, False])
        np.testing.assert_allclose(rows.after_question_ms[:2], [40 / 256 * 1000, 70 / 256 * 1000])
        np.testing.assert_allclose(rows.before_press_ms[:2], [(100 - 40) / 0.256, (120 - 70) / 0.256])
        np.testing.assert_allclose(
            rows.after_image_ms[:2], [2000 + 40 / 0.256, 2100 + 70 / 0.256], rtol=1e-9
        )

    def test_bids_preparation_never_edits_input(self):
        stage = runpy.run_path(str(ROOT / "0_preprocessing" / "read_data.py"))["stage_bids"]
        with TemporaryDirectory() as folder:
            root = Path(folder) / "source"
            good = root / "sub-001/eeg"
            good.mkdir(parents=True)
            (root / "sub-105").mkdir()
            (root / "sub-002").mkdir()
            (root / "participants.tsv").write_text("participant_id\nsub-001\nsub-002\nsub-105\n")
            event = good / "test_events.tsv"
            event.write_text("trial_type\ttrial_type\nhealth\t \n")
            dest = Path(folder) / "staged"
            with self.assertRaises(ValueError):
                stage(root, root / "bad")
            stage(root, dest)
            self.assertTrue((root / "sub-105").exists())
            self.assertTrue((root / "sub-002").exists())
            self.assertEqual(event.read_text(), "trial_type\ttrial_type\nhealth\t \n")
            self.assertEqual(
                pd.read_csv(dest / "participants.tsv").participant_id.tolist(), ["sub-001"]
            )
            self.assertEqual(
                (dest / "sub-001/eeg/test_events.tsv").read_text(),
                "event_type\ttrial_type\nhealth\tn/a\n",
            )
            with self.assertRaises(FileExistsError):
                stage(root, dest)


if __name__ == "__main__":
    unittest.main()
