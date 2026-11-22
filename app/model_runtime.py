"""Loads the local CatBoost model and serves employee-readable explanations."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from catboost import CatBoostClassifier, Pool
from .features import CATEGORICAL_FEATURES, FEATURES, build_features
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "returns_model.cbm"
CUSTOMERS_PATH = ROOT / "data" / "customers.csv"
PRODUCTS_PATH = ROOT / "data" / "products.csv"
CALL_THRESHOLD = 45.0 / (1150.0 * 0.35)
FEATURE_LABELS = {"payment_mode":"Payment method","promised_delivery_days":"Promised delivery window","discount_pct":"Checkout discount","shield_member":"Kestrel Shield segment","prior_return_rate_smoothed":"Prior return history","customer_prior_returns":"Previous returns on the account","customer_prior_orders":"Previous order count","sales_channel":"Sales channel","sku":"Selected appliance model","family":"Appliance category","expected_order_value_inr":"Reference-derived order value","list_price_inr":"Product list price","warranty_months":"Warranty length","product_age_days":"Product time since launch","customer_tenure_days":"Customer tenure","no_delivery_pincode":"Address capture status","note_has_call":"Delivery-note contact instruction","note_has_timing":"Delivery-note timing instruction","note_has_access":"Delivery-note access instruction","note_has_drop_instruction":"Delivery-note drop-off instruction","note_has_digital_contact":"Delivery-note digital-contact instruction","note_present":"Delivery note provided","note_length":"Delivery-note length","order_month":"Order month","order_weekday":"Order day of week","order_hour":"Order hour","order_quarter":"Order quarter","is_weekend":"Weekend order timing","qty":"Quantity"}

class ReturnsRiskEngine:
    def __init__(self) -> None:
        missing = [p for p in [MODEL_PATH, CUSTOMERS_PATH, PRODUCTS_PATH] if not p.exists()]
        if missing:
            raise FileNotFoundError("Missing local model/reference files: " + ", ".join(str(p) for p in missing) + ". Restore the supplied private files and follow README.md.")
        self.model = CatBoostClassifier(); self.model.load_model(str(MODEL_PATH))
        self.customers = pd.read_csv(CUSTOMERS_PATH); self.products = pd.read_csv(PRODUCTS_PATH)

    def _reason(self, feature: str, value, contribution: float) -> str:
        label = FEATURE_LABELS.get(feature, feature.replace("_", " ").capitalize())
        direction = "raises" if contribution > 0 else "reduces"
        if feature == "shield_member" and str(value).upper() == "MISSING":
            return "Customer plan status was not present in the customer reference lookup; no Shield status was assumed."
        if feature == "shield_member" and str(value).upper() == "Y":
            return f"Kestrel Shield status {direction} this individual estimate; the segment showed higher returns overall in this sample. Shield has high lifetime value, so this is context for a service-friendly call, never a hold trigger."
        if feature == "payment_mode" and str(value).lower() == "cod" and contribution > 0:
            return "Cash on delivery raises the estimate relative to the model baseline in this validation data."
        if feature in {"prior_return_rate_smoothed", "customer_prior_returns"} and contribution > 0:
            return "The customer's recorded prior return history raises the estimate."
        if feature == "no_delivery_pincode" and float(value or 0) >= 1:
            return "No delivery pincode was captured; that limits the address context available to operations."
        if feature == "promised_delivery_days": return f"The {value}-day promised delivery window {direction} the estimate in this case."
        if feature == "discount_pct": return f"The {value}% checkout discount {direction} the estimate in this case."
        if feature == "sales_channel": return f"The {value} sales channel {direction} the estimate in the historical data."
        if feature == "payment_mode": return f"The {value} payment method {direction} the estimate in the historical data."
        if feature in {"sku", "family"}: return f"The selected {label.lower()} ({value}) {direction} the estimate in this case."
        if feature.startswith("note_has_"): return f"A delivery-instruction category {direction} the estimate; the original note text is not retained."
        return f"{label} {direction} the estimate compared with the model baseline."

    def predict(self, record: dict) -> dict:
        matrix, metadata = build_features(pd.DataFrame([record]), self.customers, self.products)
        pool = Pool(matrix, cat_features=CATEGORICAL_FEATURES)
        probability = float(self.model.predict_proba(pool)[0, 1])
        shap_values = self.model.get_feature_importance(pool, type="ShapValues")[0][:-1]
        items = [(FEATURES[i], float(v), matrix.iloc[0][FEATURES[i]]) for i, v in enumerate(shap_values)]
        positive = sorted([i for i in items if i[1] > 0.015], key=lambda i: i[1], reverse=True)[:3]
        negative = sorted([i for i in items if i[1] < -0.02], key=lambda i: i[1])[:1]
        reasons = [self._reason(f, value, contribution) for f, contribution, value in positive] or ["No single order attribute strongly increases the score; treat this as a low-confidence ranking signal."]
        mitigating = [self._reason(f, value, contribution) for f, contribution, value in negative]
        meta = metadata.iloc[0].to_dict(); is_shield = str(meta.get("shield_member", "MISSING")).upper() == "Y"
        warnings = []
        if not bool(meta.get("customer_reference_found", False)):
            warnings.append("Customer ID was not found in the local customer reference; customer tenure and Shield status are missing for this score.")
        should_call = probability >= CALL_THRESHOLD
        if should_call:
            action = "Prioritise a pre-dispatch confirmation call (₹45). Do not automatically hold this order."
            if is_shield: action = "Use a service-friendly confirmation call only. Do not automatically hold a Kestrel Shield order."
        else: action = "Proceed with standard dispatch checks; this score alone does not justify a model-triggered call or hold."
        band = "high" if probability >= 0.25 else ("elevated" if should_call else "low")
        return {"order_id":str(record.get("order_id","")),"return_risk_score":round(probability,6),"risk_band":band,"call_threshold":round(CALL_THRESHOLD,6),"confirmation_call_recommended":bool(should_call),"estimated_net_call_value_inr":round(probability*.35*1150-45,2),"recommended_action":action,"reasons":reasons,"risk_reducing_factors":mitigating,"data_quality_warnings":warnings,"important_caveat":"This is a ranking aid, not a 95%-accurate decision rule. Validation supports call triage, not automatic dispatch holds. Never hold an order solely because of this score."}
