## Repository and Data Availability

This repository contains the application source code, training scripts, dependencies and automated tests.

For confidentiality reasons, original customer datasets, operational documents, model artefacts, order-level predictions and internal validation files are not included.

Running the prediction service requires the authorised CatBoost model and customer/product reference files to be provisioned separately through an approved secure channel.

The application cannot generate predictions until those files are available locally. No external paid AI API is required.

Required file	               status
artifacts/returns_model.cbm	Excluded
data/customers.csv	        Excluded
data/products.csv	          Excluded

The application explicitly checks for all three before loading the model

# Kestrel Home — Returns Risk (Variant A)

# Kestrel Home — Returns Risk (Variant A)

A local, pre-dispatch return-risk scoring application featuring a CatBoost model, FastAPI backend, employee dashboard and prediction pipeline.

## Repository and Data Availability

This repository contains the application source code, training and analysis scripts, dependencies, documentation and automated tests.

For confidentiality reasons, original customer datasets, operational documents, trained model artefacts, order-level predictions and detailed validation files are excluded from this repository.

The prediction service requires the following files to be provisioned separately through an authorised secure channel:

| Required file | Status |
|---|---|
| `artifacts/returns_model.cbm` | Excluded |
| `data/customers.csv` | Excluded |
| `data/products.csv` | Excluded |

The training and prediction pipeline additionally requires the original five input CSV files from the supplied project pack.

The application checks for the required model and reference files during initialisation. Without them, the service cannot generate predictions.

No paid external AI API or external model-hosting service is required.

The complete working package and submission outputs are maintained separately from this source-code repository.

> **Confidentiality decision:** Operations Policy v4.1 §10 says customer and operational data must not be published, uploaded to public repositories, or shared beyond the engagement team. The brief's request for a *public* GitHub repository and a root-level `predictions.csv` conflicts with that policy. This working package contains customer data, order IDs, model artefacts and predictions, so keep this repository/private ZIP within the engagement team. Do not push this folder to a public GitHub repository or use a public Google Drive link unless Kestrel gives written authorisation. This decision prioritises the supplied client policy over the conflicting publication instruction.

## 1. Run the application

Requirements: Python 3.10–3.13 and internet access only to install the open-source Python packages. No paid API key or external model service is used.

### Windows PowerShell


cd kestrel-returns-risk
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. API documentation is at **http://127.0.0.1:8000/docs** and health is at **http://127.0.0.1:8000/health**.

### macOS / Linux

```bash
cd kestrel-returns-risk
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The screen submits a single order as JSON to `POST /predict`. The endpoint returns the score, risk band, suggested call action, positive and mitigating model reasons, data-quality warnings, and a policy caveat. It runs entirely locally.

## 2. Example API request

{
  "order_id": "DEMO-001",
  "order_placed_at": "2026-11-22 12:00",
  "customer_id": "DEMO-CUSTOMER",
  "sku": "KH-AF-01",
  "sales_channel": "web",
  "payment_mode": "cod",
  "discount_pct": 10,
  "qty": 1,
  "order_value_inr": 4679.10,
  "promised_delivery_days": 6,
  "delivery_pincode": 0,
  "is_gift": "N",
  "customer_prior_orders": 0,
  "customer_prior_returns": 0,
  "delivery_note": "Please call before delivery"
}


`order_value_inr` is accepted to match the input schema but is deliberately not used by the model. The model reconstructs order value from product list price, quantity and discount because the October 2025 export is mis-scaled by exactly 100x. A customer ID absent from `data/customers.csv` is scored with missing customer-reference fields and a warning. The SKU must exist in `data/products.csv`.

## 3. Rebuild the model and predictions

The supplied `data/` directory contains the five CSVs from the pack. Re-run:

```bash
python scripts/train_and_predict.py
```

This command re-deduplicates the labelled orders, runs two chronological backtests, saves the local model in `artifacts/returns_model.cbm`, writes the performance evidence under `evidence/`, and recreates root-level `predictions.csv` in the sample-submission schema (`order_id,score`).

## 4. What the data revealed

- Training file: 11,155 rows, but only **10,504 distinct order IDs**. The **651 partner-feed imports** duplicate CRM orders; all non-source fields and labels matched. The CRM row is retained once.
- **All 748 October 2025 rows** have `order_value_inr` exactly **100x** the value implied by product list price, quantity and discount. The model uses the reference-derived amount, not the defective field.
- `last_service_event_type` and `pickup_scheduled_at` are excluded. The policy says a return creates a `REVERSE_PICKUP` event and pickup booking; Tanmay says the service fields were extracted as of export day. These are outcome leakage, not reliable dispatch-time predictors.
- Exact customer IDs, exact postcodes, city/state, raw free text and the partner source flag are not model inputs. Delivery notes are reduced in memory to coarse operational flags; raw note text is not stored in the model.
- The policy's timestamp caveat affects legacy service-resolution events; service events are excluded, so those UTC/IST inconsistencies do not enter this model.

## 5. Validation summary

Chronological validation only; later orders are never used to train a model tested on earlier orders.

| Validation window | Train rows | Validation rows | Return rate | PR-AUC (Average Precision) | ROC-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Jan–Mar 2026 | 6,252 | 2,126 | 11.62% | 0.375 | 0.768 | 0.088 |
| Apr–Jun 2026 | 8,378 | 2,126 | 11.52% | 0.399 | 0.770 | 0.086 |

On the Apr–Jun holdout, a 0.5 threshold gives 89.5% accuracy, 71.4% precision and 14.3% recall. An always-negative classifier is already 88.5% accurate because returns are only 11.5% of the sample. This is why 95% accuracy is not a useful or supportable promise here.

## 6. Business threshold and rupees

The policy gives a ₹1,150 return-handling cost and a ₹45 completed confirmation-call cost. The pilot prevented 35% of returns among called orders. The simple break-even risk is:


₹45 / (35% × ₹1,150) = 0.1118 (11.18%)


At that threshold in the Apr–Jun backtest, the model flagged **660 / 2,126** orders; **161 / 245** actual returns were in that call queue (65.7% recall, 24.4% precision). Applying the 35% pilot effect gives:


Expected avoided return-handling cost = 161 × 35% × ₹1,150 = ₹64,802.50
Completed call cost                  = 660 × ₹45             = ₹29,700.00
Estimated net                        =                            ₹35,102.50
Monthly equivalent at ~700 orders = ₹35,102.50 × (700 / 2,126) = ₹11,557.74


This is a scenario estimate, not observed uplift. It excludes refunds, gross margin, customer lifetime value, and infrastructure/staff time. The recommendation is a confirmation-call queue, **not automatic holds**. The policy says orders held more than 24 hours are cancelled about 12% of the time. Shield members are high-lifetime-value customers; a high score must never become a Shield hold instruction.

## 7. Tests


python -m unittest discover -s tests -v


Tests cover the local health route, the employee screen, a single-record prediction, invalid SKU handling, the predictions schema, row count, score bounds, and input-order alignment.

## 8. File Map

### Included in this repository

- `app/` — FastAPI application, feature engineering, model runtime and employee-facing HTML dashboard.
- `scripts/` — model training, prediction generation and error analysis scripts.
- `tests/` — automated tests for the API, dashboard and prediction pipeline.
- `requirements.txt` — Python dependencies required to install and run the application.
- `.env.example` — example environment configuration; no paid API keys are required.
- `.gitignore` — prevents confidential data, local environments, generated files and temporary files from being committed.
- `README.md` — project overview, setup instructions, methodology, validation results and limitations.

### Excluded from this repository

The following files are retained locally or supplied separately through an authorised channel because they contain confidential or sensitive project material:

- `predictions.csv` — required submission output containing one prediction per test order; shared separately through an approved channel.
- `artifacts/returns_model.cbm` — trained CatBoost model; confidential derived artefact.
- `data/` — original customer, product, training and test datasets.
- `evidence/` — detailed validation metrics, calibration results, feature importance, data-quality reports and screenshots.
- `docs/` — original client email thread, operational policy and source documents.
- `memo_to_ritu.docx` / `.md` / `.pdf` — separate business memo deliverables.
- `submission_form_draft.md` — preparation notes for the submission form.
- `recording_script.md` — screen-recording narration and demonstration instructions.
- `PRIVATE_DATA_WARNING.md` — local confidentiality reminder.

**Runtime note:** The repository contains the application source code but does not include the trained model or customer/product reference files. An authorised user must provision `artifacts/returns_model.cbm`, `data/customers.csv` and `data/products.csv` separately through an approved secure channel before the prediction service can run successfully.

This separation keeps the source-code repository lightweight while respecting the project's confidentiality requirements.

## 9. Known limitations

- Only 15 months of labels and two 3-month forward validation windows are available; the hidden July–September outcomes may drift.
- The probability estimates are imperfectly calibrated. Use the score to rank and prioritise, not as a guaranteed individual outcome.
- At the call threshold there are many false-positive calls (499 of 660 in the later backtest), while 84 of 245 returns are missed.
- The 35% call-pilot effect is a historical aggregate and may not transfer to this model-selected group.
- The model has not been prospectively tested, and no causally controlled intervention result is available.
- A production rollout needs data-refresh checks, monitoring, call-outcome logging, a Shield service guardrail, and a way to handle customer/product reference misses.
