import io
import sys
from pathlib import Path
from typing import List
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_engine.prediction import predict_transaction, account_profiles
from ml_engine.train import retrain_autoencoder_with_new_data

app = FastAPI(title="Credit Card Fraud Detection API", version="1.0.0")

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

def _parse_csv_upload(file: UploadFile) -> pd.DataFrame:
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    content = file.file.read()
    try:
        df = pd.read_csv(io.BytesIO(content), dtype={"account_no": str})
    except Exception as err:
        raise HTTPException(status_code=400, detail=f"Invalid CSV format: {err}")

    missing = [col for col in REQUIRED_CSV_COLUMNS if col not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"CSV is missing required columns: {missing}",
        )
    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    return df[REQUIRED_CSV_COLUMNS].dropna()

@app.post("/train-csv")
def train_from_csv(file: UploadFile = File(...)):
    df = _parse_csv_upload(file)
    try:
        records = df.to_dict(orient="records")
        stats = retrain_autoencoder_with_new_data(records)
        return {
            "status": "success",
            "details": stats,
            "parsed_records": records,
        }
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"CSV training failed: {err}")

@app.post("/predict-csv")
def predict_from_csv(file: UploadFile = File(...)):
    df = _parse_csv_upload(file)
    results = []
    errors = []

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
            pred["transaction_hour"] = int(row["transaction_hour"])
            pred["merchant_category"] = str(row["merchant_category"]).strip()
            pred["foreign_transaction"] = int(row["foreign_transaction"])
            pred["location_mismatch"] = int(row["location_mismatch"])
            pred["device_trust_score"] = float(row["device_trust_score"])
            pred["velocity_last_24h"] = int(row["velocity_last_24h"])
            pred["cardholder_age"] = int(row["cardholder_age"])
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



@app.get("/accounts")
def list_accounts():
    return {"accounts": sorted(account_profiles.index.astype(str).tolist())}

@app.post("/predict")
def predict(tx: TransactionInput):
    try:
        return predict_transaction(**tx.model_dump())
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Prediction error: {err}")

@app.post("/train")
def train(payload: TrainInput):
    try:
        records = [item.model_dump() for item in payload.new_records]
        stats = retrain_autoencoder_with_new_data(records)
        return {"status": "success", "details": stats}
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Training error: {err}")
