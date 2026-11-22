import unittest
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient
from app.main import app

ROOT = Path(__file__).resolve().parents[1]
CLIENT = TestClient(app)

class ReturnsRiskApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = pd.read_csv(ROOT / "data" / "test_unlabelled.csv").iloc[0].to_dict()
        wanted = ["order_id", "order_placed_at", "customer_id", "sku", "sales_channel", "payment_mode",
                  "discount_pct", "qty", "order_value_inr", "promised_delivery_days", "delivery_pincode",
                  "is_gift", "customer_prior_orders", "customer_prior_returns", "delivery_note"]
        cls.example = {k: source[k] for k in wanted}
        for key in ["order_id", "order_placed_at", "customer_id", "sku", "sales_channel", "payment_mode", "is_gift", "delivery_note"]:
            cls.example[key] = None if pd.isna(cls.example[key]) else str(cls.example[key])
        cls.example["delivery_pincode"] = int(cls.example["delivery_pincode"])
        cls.example["qty"] = int(cls.example["qty"])
        cls.example["discount_pct"] = float(cls.example["discount_pct"])
        cls.example["customer_prior_orders"] = int(cls.example["customer_prior_orders"])
        cls.example["customer_prior_returns"] = int(cls.example["customer_prior_returns"])
        cls.example["promised_delivery_days"] = int(cls.example["promised_delivery_days"])
        cls.example["order_value_inr"] = None if pd.isna(cls.example["order_value_inr"]) else float(cls.example["order_value_inr"])

    def test_health(self):
        response = CLIENT.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")
        self.assertFalse(response.json()["paid_api_required"])

    def test_screen_served(self):
        response = CLIENT.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Kestrel Home", response.text)
        self.assertIn("/predict", response.text)

    def test_single_order_prediction(self):
        response = CLIENT.post("/predict", json=self.example)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["order_id"], str(self.example["order_id"]))
        self.assertGreaterEqual(result["return_risk_score"], 0)
        self.assertLessEqual(result["return_risk_score"], 1)
        self.assertIsInstance(result["reasons"], list)
        self.assertIn("recommended_action", result)
        self.assertIn("important_caveat", result)

    def test_unknown_sku_is_rejected(self):
        bad = dict(self.example)
        bad["sku"] = "NOT-A-REAL-SKU"
        response = CLIENT.post("/predict", json=bad)
        self.assertEqual(response.status_code, 422)

    def test_predictions_file_matches_test_schema(self):
        pred = pd.read_csv(ROOT / "predictions.csv")
        test = pd.read_csv(ROOT / "data" / "test_unlabelled.csv")
        sample = pd.read_csv(ROOT / "data" / "sample_submission.csv")
        self.assertEqual(list(pred.columns), ["order_id", "score"])
        self.assertEqual(len(pred), len(test))
        self.assertEqual(pred.order_id.astype(str).tolist(), sample.order_id.astype(str).tolist())
        self.assertTrue(pred.score.between(0, 1).all())
        self.assertFalse(pred.score.isna().any())

if __name__ == "__main__":
    unittest.main()
