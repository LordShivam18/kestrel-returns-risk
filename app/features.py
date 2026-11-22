"""Leakage-aware feature engineering shared by training and inference."""
from __future__ import annotations
import numpy as np
import pandas as pd
CATEGORICAL_FEATURES = ["sales_channel", "payment_mode", "is_gift", "shield_member", "family", "sku", "order_month", "order_weekday", "order_hour", "order_quarter"]
NUMERIC_FEATURES = ["discount_pct", "qty", "promised_delivery_days", "customer_prior_orders", "customer_prior_returns", "prior_return_rate_smoothed", "has_prior_orders", "no_delivery_pincode", "expected_order_value_inr", "log_expected_value", "list_price_inr", "warranty_months", "product_age_days", "customer_tenure_days", "is_weekend", "note_present", "note_length", "note_has_call", "note_has_timing", "note_has_access", "note_has_drop_instruction", "note_has_digital_contact"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

def build_features(orders: pd.DataFrame, customers: pd.DataFrame, products: pd.DataFrame):
    """Return model matrix and metadata; excludes post-return and exact geo features.

    order_value_inr is ignored because October 2025 gateway amounts are exactly
    100x the product/discount-derived amount.
    """
    if orders.empty:
        raise ValueError("At least one order row is required.")
    x = orders.copy()
    x["order_dt"] = pd.to_datetime(x["order_placed_at"], errors="coerce")
    if x["order_dt"].isna().any():
        raise ValueError("order_placed_at must be a valid local timestamp (IST as supplied).")
    cc = [c for c in ["customer_id", "signup_date", "shield_member"] if c in customers.columns]
    pc = [c for c in ["sku", "family", "list_price_inr", "warranty_months", "launch_date"] if c in products.columns]
    if "customer_id" not in cc or "sku" not in pc:
        raise ValueError("Reference files must contain customer_id and sku keys.")
    x = x.merge(customers[cc].drop_duplicates("customer_id"), on="customer_id", how="left", validate="many_to_one")
    x["customer_reference_found"] = x["signup_date"].notna() | x["shield_member"].notna()
    x = x.merge(products[pc].drop_duplicates("sku"), on="sku", how="left", validate="many_to_one")
    if x["list_price_inr"].isna().any():
        bad = sorted(x.loc[x["list_price_inr"].isna(), "sku"].astype(str).unique().tolist())
        raise ValueError(f"Unknown SKU(s) in products reference: {', '.join(bad)}")
    x["expected_order_value_inr"] = pd.to_numeric(x["list_price_inr"], errors="coerce") * pd.to_numeric(x["qty"], errors="coerce") * (1 - pd.to_numeric(x["discount_pct"], errors="coerce") / 100.0)
    x["log_expected_value"] = np.log1p(x["expected_order_value_inr"].clip(lower=0))
    x["product_age_days"] = (x["order_dt"] - pd.to_datetime(x["launch_date"], errors="coerce")).dt.days.clip(lower=0)
    x["customer_tenure_days"] = (x["order_dt"] - pd.to_datetime(x["signup_date"], errors="coerce")).dt.days.clip(lower=0)
    po = pd.to_numeric(x["customer_prior_orders"], errors="coerce").fillna(0)
    pr = pd.to_numeric(x["customer_prior_returns"], errors="coerce").fillna(0)
    x["prior_return_rate_smoothed"] = pr / (po + 3.0)
    x["has_prior_orders"] = (po > 0).astype(int)
    x["no_delivery_pincode"] = (pd.to_numeric(x["delivery_pincode"], errors="coerce").fillna(0) == 0).astype(int)
    x["order_month"] = x["order_dt"].dt.month.astype(str)
    x["order_weekday"] = x["order_dt"].dt.dayofweek.astype(str)
    x["order_hour"] = x["order_dt"].dt.hour.astype(str)
    x["order_quarter"] = x["order_dt"].dt.quarter.astype(str)
    x["is_weekend"] = (x["order_dt"].dt.dayofweek >= 5).astype(int)
    note = x.get("delivery_note", pd.Series("", index=x.index)).fillna("").astype(str).str.lower()
    x["note_present"] = (note.str.len() > 0).astype(int)
    x["note_length"] = note.str.len().clip(upper=250)
    x["note_has_call"] = note.str.contains(r"\bcall\b|phone", regex=True).astype(int)
    x["note_has_timing"] = note.str.contains(r"weekday|weekend|morning|evening|after|before|time|only", regex=True).astype(int)
    x["note_has_access"] = note.str.contains(r"gate|security|guard|landmark|opposite|floor|lift|stairs|entrance|building", regex=True).astype(int)
    x["note_has_drop_instruction"] = note.str.contains(r"leave|deliver|door|neighbour|neighbor|reception", regex=True).astype(int)
    x["note_has_digital_contact"] = note.str.contains(r"whatsapp|message|sms", regex=True).astype(int)
    for col in CATEGORICAL_FEATURES:
        if col not in x.columns: x[col] = "MISSING"
        x[col] = x[col].fillna("MISSING").astype(str)
    for col in NUMERIC_FEATURES:
        if col not in x.columns: x[col] = np.nan
        x[col] = pd.to_numeric(x[col], errors="coerce")
    matrix = x[FEATURES].copy()
    meta_cols = ["order_id", "customer_id", "sku", "payment_mode", "sales_channel", "shield_member", "customer_prior_orders", "customer_prior_returns", "discount_pct", "promised_delivery_days", "no_delivery_pincode", "expected_order_value_inr", "family", "warranty_months", "customer_reference_found"]
    return matrix, x[[c for c in meta_cols if c in x.columns]].copy()
