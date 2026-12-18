from pathlib import Path
import numpy as np
import pandas as pd
from ml_engine.model_loader import load_model, load_artifacts

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_PATH = PROJECT_ROOT / "artifacts" / "fraud_artifacts.joblib"
RAW_DATA_PATH = (
    PROJECT_ROOT
    / "ml_engine"
    / "data"
    / "raw"
    / "credit_card_transactions_10000_unlabelled.csv"
)

TRANSACTION_RATIO_THRESHOLD = 1.25
MINIMUM_ACCOUNT_HISTORY = 5

_cached_mtime = None
model = None
artifacts = None
preprocessor = None
account_profiles = None
global_autoencoder_threshold = None
minimum_account_history = MINIMUM_ACCOUNT_HISTORY
model_features = None

def _ensure_latest_artifacts():
    global _cached_mtime, model, artifacts, preprocessor, account_profiles
    global global_autoencoder_threshold, minimum_account_history, model_features

    current_mtime = ARTIFACTS_PATH.stat().st_mtime if ARTIFACTS_PATH.exists() else None
    if model is not None and current_mtime == _cached_mtime:
        return

    model = load_model()
    artifacts = load_artifacts()
    _cached_mtime = current_mtime

    preprocessor = artifacts["preprocessor"]
    account_profiles = artifacts["account_profiles"].copy()
    account_profiles.index = account_profiles.index.astype(str)
    global_autoencoder_threshold = artifacts.get("anomaly_threshold")
    minimum_account_history = int(
        artifacts.get("minimum_account_history", MINIMUM_ACCOUNT_HISTORY)
    )
    model_features = list(artifacts["model_features"])

    if "max_amount" not in account_profiles.columns:
        if not RAW_DATA_PATH.exists():
            raise FileNotFoundError(
                f"Raw transaction dataset not found: {RAW_DATA_PATH}"
            )
        historical_df = pd.read_csv(
            RAW_DATA_PATH,
            dtype={"account_no": str},
            usecols=["account_no", "amount"],
        )
        account_profiles["max_amount"] = (
            historical_df.groupby("account_no")["amount"]
            .max()
            .reindex(account_profiles.index)
        )

    if account_profiles["max_amount"].isna().any():
        raise ValueError(
            "Account profiles are missing maximum historical transaction amounts."
        )

    if "mean_amount" not in account_profiles.columns:
        raise ValueError("mean_amount is missing from account_profiles.")

_ensure_latest_artifacts()

def calculate_transaction_ratio(transaction_amount, max_historical_amount):
    if max_historical_amount < 0:
        raise ValueError(
            "Maximum historical transaction amount cannot be negative."
        )
    if max_historical_amount == 0:
        return float("inf") if transaction_amount > 0 else 0.0
    return transaction_amount / max_historical_amount

def is_ratio_anomaly(transaction_amount, max_historical_amount, account_profile=None):
    if max_historical_amount < 0:
        raise ValueError(
            "Maximum historical transaction amount cannot be negative."
        )
    max_spike = transaction_amount > max_historical_amount * TRANSACTION_RATIO_THRESHOLD

    habit_spike = False
    if account_profile is not None:
        history_count = int(account_profile.get("transaction_count", 0))
        person_upper = account_profile.get("person_range_upper")
        if (
            history_count >= minimum_account_history
            and person_upper is not None
            and pd.notna(person_upper)
            and float(person_upper) > 0
        ):
            habit_spike = transaction_amount > float(person_upper) * 2.5

    return bool(max_spike or habit_spike)

def select_autoencoder_threshold(account_profile, global_threshold, minimum_history):
    history_count = int(account_profile.get("transaction_count", 0))
    account_threshold = account_profile.get("autoencoder_threshold")
    if (
        history_count >= minimum_history
        and account_threshold is not None
        and pd.notna(account_threshold)
        and np.isfinite(float(account_threshold))
    ):
        return float(account_threshold)

    if (
        global_threshold is not None
        and pd.notna(global_threshold)
        and np.isfinite(float(global_threshold))
    ):
        return float(global_threshold)

    raise ValueError(
        "No valid account or global autoencoder threshold is available."
    )

def get_risk_level(ratio_anomaly, autoencoder_anomaly):
    if ratio_anomaly and autoencoder_anomaly:
        return "High Risk"
    if ratio_anomaly or autoencoder_anomaly:
        return "Suspicious"
    return "Normal"

def predict_transaction(
    account_no,
    amount,
    transaction_hour,
    merchant_category,
    foreign_transaction,
    location_mismatch,
    device_trust_score,
    velocity_last_24h,
    cardholder_age,
):
    _ensure_latest_artifacts()

    account_no = str(account_no).strip()
    amount = float(amount)

    if not account_no:
        raise ValueError("Account number is required.")
    if amount <= 0:
        raise ValueError("Transaction amount must be greater than zero.")
    if account_no not in account_profiles.index:
        raise ValueError(f"Account {account_no} not found in account profiles.")

    profile = account_profiles.loc[account_no]
    autoencoder_threshold = select_autoencoder_threshold(
        profile,
        global_autoencoder_threshold,
        minimum_account_history,
    )

    mean_amount = float(profile["mean_amount"])
    max_amount = float(profile["max_amount"])
    person_lower = float(profile.get("person_range_lower", mean_amount))
    person_upper = float(profile.get("person_range_upper", max_amount))

    transaction_ratio = calculate_transaction_ratio(amount, max_amount)
    ratio_anomaly = is_ratio_anomaly(amount, max_amount, profile)

    prediction_df = pd.DataFrame(
        [
            {
                "amount": amount,
                "transaction_hour": int(transaction_hour),
                "merchant_category": str(merchant_category),
                "foreign_transaction": int(foreign_transaction),
                "location_mismatch": int(location_mismatch),
                "device_trust_score": float(device_trust_score),
                "velocity_last_24h": int(velocity_last_24h),
                "cardholder_age": int(cardholder_age),
            }
        ]
    )[model_features]

    transformed = preprocessor.transform(prediction_df)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=np.float32)

    reconstruction = model.predict(transformed, verbose=0)
    reconstruction_error = float(
        np.mean(np.square(transformed - reconstruction), axis=1)[0]
    )

    
    sq_errors = np.square(transformed - reconstruction)[0]
    total_sq_error = float(np.sum(sq_errors)) or 1.0

    try:
        raw_names = preprocessor.get_feature_names_out()
    except Exception:
        raw_names = [f"feature_{i}" for i in range(len(sq_errors))]

    
    feature_contributions = {}
    for raw_name, err in zip(raw_names, sq_errors):
        clean_name = (
            raw_name.replace("numeric__", "")
            .replace("categorical__", "")
        )
        if clean_name.startswith("merchant_category_"):
            clean_name = "Merchant Category"
        else:
            clean_name = clean_name.replace("_", " ").title()

        feature_contributions[clean_name] = feature_contributions.get(clean_name, 0.0) + float(err)

    ranked_factors = sorted(
        feature_contributions.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    top_risk_factors = [
        {
            "feature": name,
            "error": round(err, 6),
            "share_pct": round((err / total_sq_error) * 100, 1),
        }
        for name, err in ranked_factors[:3]
        if (err / total_sq_error) >= 0.15
    ]


    autoencoder_anomaly = bool(reconstruction_error > autoencoder_threshold)
    fraud_detected = bool(ratio_anomaly or autoencoder_anomaly)
    risk_level = get_risk_level(ratio_anomaly, autoencoder_anomaly)
    final_result = "Fraud" if fraud_detected else "Not Fraud"

    return {
        "account_no": account_no,
        "amount": amount,
        "mean_amount": mean_amount,
        "max_amount": max_amount,
        "person_range_lower": person_lower,
        "person_range_upper": person_upper,
        "transaction_ratio": float(transaction_ratio),
        "ratio_threshold": TRANSACTION_RATIO_THRESHOLD,
        "ratio_anomaly": bool(ratio_anomaly),
        "reconstruction_error": reconstruction_error,
        "anomaly_threshold": float(autoencoder_threshold),
        "autoencoder_anomaly": bool(autoencoder_anomaly),
        "risk_level": risk_level,
        "fraud_detected": fraud_detected,
        "anomaly": "Yes" if fraud_detected else "No",
        "final_result": final_result,
    }

