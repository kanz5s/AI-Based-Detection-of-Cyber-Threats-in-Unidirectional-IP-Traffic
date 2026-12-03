import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.demo_data import make_demo_data
import src.pipeline as pipeline_mod
from src.pipeline import prepare_dataset, train_models, predict_flows


class TrackerPipelineTests(unittest.TestCase):
    def test_demo_pipeline(self):
        df = make_demo_data(300)
        prepared, features, notes = prepare_dataset(df, "Label")
        bundle, metrics = train_models(prepared, features)
        result = predict_flows(prepared, features, bundle)
        self.assertEqual(len(result), len(df))
        self.assertIn("Prediction", result.columns)
        self.assertIn("Anomaly", result.columns)
        self.assertIn("Evidence", result.columns)
        self.assertIn("accuracy", metrics)

    def test_empty_dataset_rejected(self):
        with self.assertRaises(ValueError):
            prepare_dataset(make_demo_data(10).iloc[0:0])

    def test_unlabeled_pipeline(self):
        df = make_demo_data(200).drop(columns=["Label"])
        prepared, features, notes = prepare_dataset(df, label_column=None)
        bundle, metrics = train_models(prepared, features)
        result = predict_flows(prepared, features, bundle)
        self.assertEqual(metrics["status"], "unlabeled")
        self.assertEqual(len(result), len(df))
        self.assertTrue(set(result["Prediction"]).issubset({"UNLABELED_ANOMALY", "UNLABELED_NORMAL"}))
        self.assertTrue(result["Evidence"].notna().all())

    def test_high_cardinality_ips_bounded_and_preserved(self):
        df = make_demo_data(400)
        df["Source IP"] = [f"10.0.{i // 250}.{i % 250 + 1}" for i in range(len(df))]
        df["Destination IP"] = [f"198.51.{i // 250}.{i % 250 + 1}" for i in range(len(df))]
        df["Timestamp"] = [f"2026-01-01 00:{i % 60:02d}:00" for i in range(len(df))]
        prepared, features, _ = prepare_dataset(df, "Label")
        bundle, _ = train_models(prepared, features)
        result = predict_flows(prepared, features, bundle)

        self.assertIn("source_ip", result.columns)
        self.assertIn("destination_ip", result.columns)
        self.assertNotIn("Timestamp", features)
        # Raw high-cardinality IP strings must not expand into hundreds of OHE columns.
        encoded_names = list(bundle["preprocessor"].get_feature_names_out())
        self.assertLess(len(encoded_names), 40)
        # Numeric features should be stored in float32 for memory efficiency.
        self.assertEqual(prepared["duration"].dtype, np.float32)

    def test_chunked_prediction_and_inf_cleaning(self):
        df = make_demo_data(250)
        df.loc[0, "Flow Duration"] = 0.0
        df["Total Fwd Packets"] = df["Total Fwd Packets"].astype(float)
        df.loc[1, "Total Fwd Packets"] = np.inf
        prepared, features, _ = prepare_dataset(df, "Label")
        bundle, _ = train_models(prepared, features)

        full_res = predict_flows(prepared, features, bundle)
        with patch.object(pipeline_mod, "_PREDICT_CHUNK_SIZE", 64):
            chunked_res = predict_flows(prepared, features, bundle)

        pd.testing.assert_frame_equal(full_res, chunked_res)
        self.assertTrue((chunked_res["Model Score"].dropna() >= 0.0).all())
        self.assertTrue((chunked_res["Model Score"].dropna() <= 1.0).all())


if __name__ == "__main__":
    unittest.main()
