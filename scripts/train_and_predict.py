#!/usr/bin/env python3
"""Rebuild the Kestrel return-risk model and predictions from the supplied data pack."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.features import CATEGORICAL_FEATURES, FEATURES, build_features

DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
EVIDENCE = ROOT / "evidence"
ARTIFACTS.mkdir(exist_ok=True); EVIDENCE.mkdir(exist_ok=True)
CALL_THRESHOLD = 45.0 / (1150.0 * 0.35)


def new_model():
    return CatBoostClassifier(
        iterations=650, depth=5, learning_rate=0.035, l2_leaf_reg=5,
        loss_function="Logloss", eval_metric="PRAUC", verbose=False,
        random_seed=42, allow_writing_files=False,
    )


def safe_metrics(y_true, p):
    y_true = np.asarray(y_true).astype(int); p = np.asarray(p).astype(float)
    pred05 = p >= 0.5
    cut = p >= CALL_THRESHOLD
    def cm(pred):
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                "n_flagged": int(np.sum(pred)),
                "precision": float(precision_score(y_true, pred, zero_division=0)),
                "recall": float(recall_score(y_true, pred, zero_division=0)),
                "f1": float(f1_score(y_true, pred, zero_division=0)),
                "accuracy": float(accuracy_score(y_true, pred))}
    return {
        "n": int(len(y_true)), "return_rate": float(y_true.mean()),
        "pr_auc_average_precision": float(average_precision_score(y_true, p)),
        "roc_auc": float(roc_auc_score(y_true, p)),
        "brier_score": float(brier_score_loss(y_true, p)),
        "accuracy_at_0_5": cm(pred05),
        "call_policy_threshold": float(CALL_THRESHOLD),
        "call_policy_operating_point": cm(cut),
    }


def main():
    train_path = DATA / "train.csv"
    test_path = DATA / "test_unlabelled.csv"
    customers_path = DATA / "customers.csv"
    products_path = DATA / "products.csv"
    sample_path = DATA / "sample_submission.csv"
    train_raw = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    customers = pd.read_csv(customers_path)
    products = pd.read_csv(products_path)
    sample = pd.read_csv(sample_path)

    original_rows = len(train_raw)
    duplicate_order_ids = int(train_raw.order_id.duplicated().sum())
    dup_check = train_raw.groupby("order_id").nunique(dropna=False)
    disagreements = int(dup_check.drop(columns=["source"], errors="ignore").gt(1).any(axis=1).sum())
    label_disagreements = int(train_raw.groupby("order_id").returned.nunique().gt(1).sum())
    # Prefer the CRM canonical record; Tanmay says partner_feed rows are re-imports.
    train_raw["_crm_rank"] = train_raw.source.eq("crm").astype(int)
    train = train_raw.sort_values(["order_id", "_crm_rank"], ascending=[True, False]).drop_duplicates("order_id").drop(columns="_crm_rank").reset_index(drop=True)
    y = train.returned.astype(int)
    dt = pd.to_datetime(train.order_placed_at)
    X, _ = build_features(train, customers, products)

    # Two forward-in-time backtests: model never trains on observations later than validation.
    windows = [("2026-01_to_2026-03", dt < "2026-01-01", (dt >= "2026-01-01") & (dt < "2026-04-01")),
               ("2026-04_to_2026-06", dt < "2026-04-01", dt >= "2026-04-01")]
    all_metrics = {}
    last_validation = None
    for name, train_mask, val_mask in windows:
        model = new_model()
        model.fit(X.loc[train_mask], y.loc[train_mask], cat_features=CATEGORICAL_FEATURES)
        p = model.predict_proba(X.loc[val_mask])[:, 1]
        metrics = safe_metrics(y.loc[val_mask], p)
        metrics["n_train"] = int(train_mask.sum())
        all_metrics[name] = metrics
        if name == "2026-04_to_2026-06":
            last_validation = (y.loc[val_mask].to_numpy(), p, train.loc[val_mask].reset_index(drop=True))

    # Refit the selected specification on all unique labelled orders.
    final_model = new_model()
    final_model.fit(X, y, cat_features=CATEGORICAL_FEATURES)
    final_model.save_model(str(ARTIFACTS / "returns_model.cbm"))

    Xt, _ = build_features(test, customers, products)
    test_scores = final_model.predict_proba(Xt)[:, 1]
    score_map = pd.DataFrame({"order_id": test.order_id.astype(str), "score": test_scores})
    if sample.order_id.astype(str).tolist() != test.order_id.astype(str).tolist():
        if set(sample.order_id.astype(str)) != set(test.order_id.astype(str)):
            raise ValueError("sample_submission order IDs do not match test_unlabelled.")
        score_map = sample[["order_id"]].astype({"order_id": str}).merge(score_map, on="order_id", how="left", validate="one_to_one")
    else:
        score_map = score_map[["order_id", "score"]]
    if score_map.score.isna().any() or len(score_map) != len(test):
        raise ValueError("Predictions are incomplete or contain NaN values.")
    score_map.to_csv(ROOT / "predictions.csv", index=False, float_format="%.8f")

    yv, pv, val_rows = last_validation
    op = safe_metrics(yv, pv)
    calls = pv >= CALL_THRESHOLD
    n_calls = int(calls.sum())
    caught_returns = int(((yv == 1) & calls).sum())
    prevented_return_cost = caught_returns * 0.35 * 1150.0
    call_cost = n_calls * 45.0
    op_economics = {
        "validation_period": "2026-04-01 to 2026-06-30",
        "orders": int(len(yv)), "calls": n_calls, "actual_returns_in_call_queue": caught_returns,
        "assumed_prevention_rate": 0.35, "return_handling_cost_inr": 1150,
        "confirmation_call_cost_inr": 45,
        "estimated_prevented_return_handling_cost_inr": round(prevented_return_cost, 2),
        "confirmation_call_cost_total_inr": round(call_cost, 2),
        "estimated_net_saving_inr": round(prevented_return_cost - call_cost, 2),
        "estimated_monthly_net_saving_at_700_orders": round((prevented_return_cost - call_cost) / 3.0, 2),
        "assumptions": ["35% call-pilot prevention transfers to the validation call queue", "Rs 1,150 is the policy's return handling cost excluding refund", "No automatic dispatch holds; hold-cancellation losses are therefore not modelled", "This is a backtest estimate, not observed intervention uplift"],
    }
    val_meta = val_rows.copy(); val_meta["actual_returned"] = yv; val_meta["score"] = pv
    val_meta["score_decile"] = pd.qcut(val_meta.score, 10, labels=False, duplicates="drop") + 1
    calibration = val_meta.groupby("score_decile", as_index=False).agg(n=("actual_returned", "size"), mean_score=("score", "mean"), actual_return_rate=("actual_returned", "mean"))
    calibration.to_csv(EVIDENCE / "calibration_deciles.csv", index=False, float_format="%.5f")

    # Summarise anomalies and known constraints.
    product_ref = products[["sku", "list_price_inr"]]
    ratio = train_raw.merge(product_ref, on="sku", how="left")
    ratio["expected"] = ratio.list_price_inr * ratio.qty * (1 - ratio.discount_pct / 100.0)
    ratio["amount_ratio"] = ratio.order_value_inr / ratio.expected
    oct = ratio[pd.to_datetime(ratio.order_placed_at).dt.to_period("M").astype(str) == "2025-10"]
    data_quality = {
        "train_raw_rows": original_rows, "train_unique_order_ids": int(len(train)),
        "duplicate_rows_removed": duplicate_order_ids, "duplicate_feature_disagreements_excluding_source": disagreements,
        "duplicate_label_disagreements": label_disagreements, "unique_train_return_rate": float(y.mean()),
        "test_rows": int(len(test)), "test_duplicate_order_ids": int(test.order_id.duplicated().sum()),
        "october_2025_rows": int(len(oct)), "october_ratio_median": float(oct.amount_ratio.median()),
        "october_ratio_all_100x": bool(np.allclose(oct.amount_ratio, 100.0, rtol=0, atol=1e-8)),
        "excluded_columns": ["last_service_event_type", "pickup_scheduled_at", "source", "order_id", "customer_id", "delivery_pincode exact value", "city", "state", "raw delivery_note", "order_value_inr"],
        "excluded_reason": "Return-event/pickup fields are downstream of return approval; source is a partner-feed duplicate marker; identifiers/precise geography/free text are privacy and leakage risks; order_value_inr has a documented 100x October defect.",
    }
    (EVIDENCE / "validation_metrics.json").write_text(json.dumps({"windows": all_metrics, "operating_economics": op_economics, "data_quality": data_quality}, indent=2))
    (EVIDENCE / "operating_economics.json").write_text(json.dumps(op_economics, indent=2))
    (EVIDENCE / "data_quality.json").write_text(json.dumps(data_quality, indent=2))
    importance = pd.DataFrame({"feature": FEATURES, "importance": final_model.feature_importances_}).sort_values("importance", ascending=False)
    importance.to_csv(EVIDENCE / "feature_importance.csv", index=False, float_format="%.5f")
    manifest = {"model": "CatBoostClassifier", "iterations": 650, "depth": 5, "learning_rate": 0.035, "l2_leaf_reg": 5, "random_seed": 42, "training_rows_unique": int(len(train)), "positive_rate": float(y.mean()), "feature_count": len(FEATURES), "features": FEATURES, "categorical_features": CATEGORICAL_FEATURES, "decision_threshold_for_call": CALL_THRESHOLD, "paid_api_calls": 0}
    (ARTIFACTS / "model_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"saved_model": str(ARTIFACTS / 'returns_model.cbm'), "predictions": str(ROOT / 'predictions.csv'), "predictions_rows": len(score_map), "validation": all_metrics, "economics": op_economics, "data_quality": data_quality}, indent=2))

if __name__ == "__main__": main()
