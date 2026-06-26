import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import mitbih_wavelet_svm_experiment as exp


class MitbihExperimentTests(unittest.TestCase):
    def test_aami_mapping_groups_core_symbols(self):
        self.assertEqual(exp.map_aami_symbol("N"), "N")
        self.assertEqual(exp.map_aami_symbol("L"), "N")
        self.assertEqual(exp.map_aami_symbol("A"), "S")
        self.assertEqual(exp.map_aami_symbol("V"), "V")
        self.assertEqual(exp.map_aami_symbol("F"), "F")
        self.assertEqual(exp.map_aami_symbol("/"), "Q")
        self.assertIsNone(exp.map_aami_symbol("+"))

    def test_extract_features_returns_fixed_length_numeric_vector(self):
        rng = np.random.default_rng(123)
        beat = np.sin(np.linspace(0, 3 * np.pi, 256)) + 0.01 * rng.normal(size=256)
        feature = exp.extract_dwt_rr_features(beat, pre_rr=0.8, post_rr=0.9, local_mean_rr=0.85)
        self.assertEqual(feature.ndim, 1)
        self.assertEqual(feature.size, exp.FEATURE_DIM)
        self.assertTrue(np.isfinite(feature).all())

    def test_metric_table_uses_expected_confusion_matrix_formulas(self):
        labels = ["N", "S", "V"]
        cm = np.array(
            [
                [8, 1, 1],
                [2, 5, 1],
                [0, 1, 6],
            ]
        )
        table, acc = exp.metrics_from_confusion(cm, labels)
        self.assertEqual(round(acc, 4), round((8 + 5 + 6) / cm.sum(), 4))
        n_row = table["N"]
        self.assertEqual(round(n_row["Se"], 4), round(8 / 10, 4))
        self.assertEqual(round(n_row["+P"], 4), round(8 / 10, 4))
        self.assertEqual(round(n_row["F1"], 4), round(2 * 8 / (2 * 8 + 2 + 2), 4))

    def test_run_experiment_passes_pn_dir_into_dataset_and_summary(self):
        labels = np.array(["N", "N", "S", "S", "V", "V", "F", "F", "Q", "Q"] * 4)
        records = np.array(["101", "100"] * 20)
        X = np.arange(labels.size * exp.FEATURE_DIM, dtype=float).reshape(labels.size, exp.FEATURE_DIM)

        calls = []

        def fake_build_dataset(record_ids, pn_dir="mitdb", verbose=False):
            calls.append((record_ids, pn_dir, verbose))
            return exp.Dataset(
                X=X,
                y=labels,
                records=records,
                distribution=dict(zip(*np.unique(labels, return_counts=True))),
                record_summary=[],
            )

        original_build_dataset = exp.build_dataset
        original_train = exp.RECORD_TRAIN
        original_test = exp.RECORD_TEST
        try:
            exp.build_dataset = fake_build_dataset
            exp.RECORD_TRAIN = ["101"]
            exp.RECORD_TEST = ["100"]
            with TemporaryDirectory() as tmp:
                summary = exp.run_experiment(
                    output_dir=Path(tmp),
                    pn_dir="data/mitdb",
                    pca_components=3,
                    max_train_per_class=3,
                    max_test_per_class=3,
                    seed=7,
                )
        finally:
            exp.build_dataset = original_build_dataset
            exp.RECORD_TRAIN = original_train
            exp.RECORD_TEST = original_test

        self.assertEqual(calls[0][1], "data/mitdb")
        self.assertEqual(summary["dataset"]["pn_dir"], "data/mitdb")


if __name__ == "__main__":
    unittest.main()
