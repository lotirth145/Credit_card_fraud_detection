import io
import logging
import os
import secrets
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import List

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Security, Depends, BackgroundTasks, Request
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from ml_engine.prediction import predict_transaction, account_profiles
from ml_engine.train import retrain_autoencoder_with_new_data

logger = logging.getLogger("fraud_api")
logging.basicConfig(level=logging.INFO)

API_KEY_NAME = "X-API-Key"
EXPECTED_API_KEY = os.getenv("FRAUD_API_KEY", "")
if not EXPECTED_API_KEY:
    raise RuntimeError("FRAUD_API_KEY must be set in .env before starting FastAPI.")

MAX_CSV_BYTES = int(os.getenv("MAX_CSV_SIZE_MB", "5")) * 1024 * 1024
RATE_LIMIT_MAX_REQUESTS = 60
RATE_LIMIT_WINDOW_SEC = 60
_request_log = defaultdict(list)


TRAINING_STATUS = {
    "state": "idle",       
    "message": "No training run started yet.",
    "details": None,
}

api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

def verify_api_key(api_key: str = Security(api_key_header)):
    if not api_key or not secrets.compare_digest(api_key, EXPECTED_API_KEY):
        raise HTTPException(
            status_code=403,
            detail="Forbidden: Invalid or missing X-API-Key header.",
        )
    return api_key

def rate_limiter(request: Request):
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    recent = [ts for ts in _request_log[client_ip] if now - ts < RATE_LIMIT_WINDOW_SEC]
    if len(recent) >= RATE_LIMIT_MAX_REQUESTS:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait a minute before trying again.",
        )
    recent.append(now)
    _request_log[client_ip] = recent

app = FastAPI(title="Credit Card Fraud Detection API", version="2.1.0")

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled FastAPI error on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"},
    )

REQUIRED_CSV_COLUMNS = [
    "account_no",
    "amount",
    "transaction_hour",
    "merchant_category",
    "foreign_transaction",
    "location_mismatch",
    "device_trust_score",
    "velocity_last_24h",
    "cardholder_age",
]

class TransactionInput(BaseModel):
    account_no: str = Field(..., min_length=1)
    amount: float = Field(..., gt=0)
    transaction_hour: int = Field(..., ge=0, le=23)
    merchant_category: str
    foreign_transaction: int = Field(..., ge=0, le=1)
    location_mismatch: int = Field(..., ge=0, le=1)
    device_trust_score: float = Field(..., ge=0, le=100)
    velocity_last_24h: int = Field(..., ge=0)
    cardholder_age: int = Field(..., ge=18, le=100)

class TrainInput(BaseModel):
    new_records: List[TransactionInput] = Field(default_factory=list)

def _run_background_training(records: list[dict]):
    global TRAINING_STATUS
    TRAINING_STATUS = {
        "state": "running",
        "message": f"Retraining model on {len(records)} new records...",
        "details": None,
    }
    try:
        stats = retrain_autoencoder_with_new_data(records)
        TRAINING_STATUS = {
            "state": "completed",
            "message": f"Model retrained successfully on {stats['total_rows']} total rows (Threshold: {stats['threshold']}).",
            "details": stats,
        }
    except Exception as err:
        logger.exception("Background model retraining failed")
        TRAINING_STATUS = {
            "state": "failed",
            "message": f"Training failed: {str(err)}",
            "details": None,
        }

def _parse_csv_upload(file: UploadFile) -> pd.DataFrame:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    content = file.file.read(MAX_CSV_BYTES + 1)
    if len(content) > MAX_CSV_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"CSV file exceeds the {MAX_CSV_BYTES // (1024 * 1024)} MB size limit.",
        )
    try:
        df = pd.read_csv(io.BytesIO(content), dtype={"account_no": str})
    except Exception as err:
        raise HTTPException(status_code=400, detail=f"Invalid CSV format: {err}")

    missing = [col for col in REQUIRED_CSV_COLUMNS if col not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"CSV is missing required columns: {missing}")
    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    return df[REQUIRED_CSV_COLUMNS].dropna()

# @app.get("/health")
# def health():
#     return {"status": "healthy", "accounts_loaded": len(account_profiles)}

@app.get("/train-status", dependencies=[Depends(verify_api_key)])
def get_train_status():
    return TRAINING_STATUS

@app.post("/predict", dependencies=[Depends(verify_api_key), Depends(rate_limiter)])
def predict(tx: TransactionInput):
    try:
        return predict_transaction(**tx.model_dump())
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))

@app.post("/train", dependencies=[Depends(verify_api_key), Depends(rate_limiter)])
def train(payload: TrainInput, background_tasks: BackgroundTasks):
    if TRAINING_STATUS["state"] == "running":
        raise HTTPException(status_code=409, detail="Model training is already in progress.")
    records = [item.model_dump() for item in payload.new_records]
    background_tasks.add_task(_run_background_training, records)
    return {
        "status": "started",
        "message": "Background model retraining started. Check /train-status for completion.",
    }

@app.post("/train-csv", dependencies=[Depends(verify_api_key), Depends(rate_limiter)])
def train_from_csv(file: UploadFile = File(...), background_tasks: BackgroundTasks = None):
    if TRAINING_STATUS["state"] == "running":
        raise HTTPException(status_code=409, detail="Model training is already in progress.")
    df = _parse_csv_upload(file)
    records = df.to_dict(orient="records")
    background_tasks.add_task(_run_background_training, records)
    return {
        "status": "started",
        "message": f"Uploaded {len(records)} rows. Background model retraining started.",
        "parsed_records": records,
    }

@app.post("/predict-csv", dependencies=[Depends(verify_api_key), Depends(rate_limiter)])
def predict_from_csv(file: UploadFile = File(...)):
    df = _parse_csv_upload(file)
    results, errors = [], []
    for idx, row in df.iterrows():
        try:
            pred = predict_transaction(
                account_no=str(row["account_no"]).strip(),
                amount=float(row["amount"]),
                transaction_hour=int(row["transaction_hour"]),
                merchant_category=str(row["merchant_category"]).strip(),
                foreign_transaction=int(row["foreign_transaction"]),
                location_mismatch=int(row["location_mismatch"]),
                device_trust_score=float(row["device_trust_score"]),
                velocity_last_24h=int(row["velocity_last_24h"]),
                cardholder_age=int(row["cardholder_age"]),
            )
            for col in REQUIRED_CSV_COLUMNS:
                if col != "account_no":
                    pred[col] = row[col]
            results.append(pred)
        except Exception as err:
            errors.append({"row": int(idx) + 2, "account_no": str(row["account_no"]), "error": str(err)})

    return {
        "total_processed": len(results),
        "fraud_count": sum(1 for r in results if r["fraud_detected"]),
        "not_fraud_count": sum(1 for r in results if not r["fraud_detected"]),
        "results": results,
        "errors": errors,
    }

