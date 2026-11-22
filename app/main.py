from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .model_runtime import ReturnsRiskEngine
app = FastAPI(title="Kestrel Home Returns Risk", version="1.0.0")
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
try: engine = ReturnsRiskEngine(); engine_error: Optional[str] = None
except Exception as exc: engine = None; engine_error = str(exc)
class OrderInput(BaseModel):
    order_id: str = Field(default="MANUAL-ORDER", min_length=1, max_length=80)
    order_placed_at: str
    customer_id: str = Field(..., min_length=1, max_length=80)
    sku: str = Field(..., min_length=1, max_length=80)
    sales_channel: str
    payment_mode: str
    discount_pct: float = Field(ge=0, le=100)
    qty: int = Field(ge=1, le=100)
    order_value_inr: Optional[float] = None
    promised_delivery_days: int = Field(ge=0, le=90)
    delivery_pincode: int = 0
    is_gift: str = "N"
    customer_prior_orders: int = Field(default=0, ge=0)
    customer_prior_returns: int = Field(default=0, ge=0)
    delivery_note: Optional[str] = None
@app.get("/")
def home(): return FileResponse(Path(__file__).parent / "static" / "index.html")
@app.get("/health")
def health():
    if engine is None: return {"status":"not_ready","detail":engine_error}
    return {"status":"ok","model":"CatBoost local model","paid_api_required":False}
@app.post("/predict")
def predict(order: OrderInput):
    if engine is None: raise HTTPException(status_code=503, detail=f"Local model not ready: {engine_error}")
    try: return engine.predict(order.model_dump())
    except ValueError as exc: raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc: raise HTTPException(status_code=500, detail=f"Prediction failed safely: {exc}") from exc
