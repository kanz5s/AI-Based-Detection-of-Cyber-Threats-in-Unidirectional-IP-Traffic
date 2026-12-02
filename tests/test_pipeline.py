import unittest
from src.demo_data import make_demo_data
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
        self.assertIn("accuracy", metrics)

    def test_empty_dataset_rejected(self):
        from src.pipeline import prepare_dataset
        with self.assertRaises(ValueError):
            prepare_dataset(make_demo_data(10).iloc[0:0])

if __name__ == "__main__":
    unittest.main()
