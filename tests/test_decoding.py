"""Small scientific regression checks. No participant data or network required."""

import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import roc_auc_score

from alignment_comparison.matched import load_pair
from general_hmp.run_general import fold_auc, template_fold
from professor_checks.run_checks import folds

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
