from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIGINAL_DATA_PATH = (
    PROJECT_ROOT
    / "ml_engine"
    / "data"
    / "raw"
    / "credit_card_transactions_10000_unlabelled.csv"
)
MODEL_PATH = PROJECT_ROOT / "artifacts" / "fraud_autoencoder.keras"
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "fraud_artifacts.joblib"

MINIMUM_ACCOUNT_HISTORY = 5

def calculate_account_thresholds(
    account_numbers,
    reconstruction_errors,
    minimum_history,
):
    error_history = pd.DataFrame(
        {
            "account_no": pd.Series(account_numbers, dtype=str).to_numpy(),
            "reconstruction_error": reconstruction_errors,
        }
    )
    account_errors = error_history.groupby("account_no")["reconstruction_error"]
    account_thresholds = account_errors.quantile(0.99)
    history_counts = account_errors.size()
    return account_thresholds.where(history_counts >= minimum_history)

def retrain_autoencoder_with_new_data(new_records: list[dict]) -> dict:
    if not ORIGINAL_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Original transaction data not found: {ORIGINAL_DATA_PATH}"
        )
    if not ARTIFACT_PATH.exists() or not MODEL_PATH.exists():
        raise FileNotFoundError(
            "The saved model or preprocessing artifacts are missing."
        )

    original_data = pd.read_csv(
        ORIGINAL_DATA_PATH,
        dtype={"account_no": str},
    )
    if original_data.empty:
        raise ValueError("Original transaction data must contain at least one row.")

    if new_records:
        new_data = pd.DataFrame(new_records)
        new_data["account_no"] = new_data["account_no"].astype(str)
        if "transaction_hour" not in new_data.columns:
            new_data["transaction_hour"] = np.nan
        combined_data = pd.concat(
            [original_data, new_data],
            ignore_index=True,
        )
    else:
        combined_data = original_data.copy()

    artifacts = joblib.load(ARTIFACT_PATH)
    model_features = list(artifacts["model_features"])

    missing_features = [
        feature for feature in model_features
        if feature not in combined_data.columns
    ]
    if missing_features:
        raise ValueError(
            f"Transaction data is missing model features: {missing_features}"
        )

    combined_data["transaction_hour"] = pd.to_numeric(
        combined_data["transaction_hour"],
        errors="coerce",
    )
    missing_hours = combined_data["transaction_hour"].isna()
    if missing_hours.any():
        historical_hours = pd.to_numeric(
            original_data["transaction_hour"],
            errors="coerce",
        ).dropna()
        if historical_hours.empty:
            raise ValueError(
                "Missing transaction hours cannot be filled from historical data."
            )
        combined_data["transaction_hour"] = combined_data[
            "transaction_hour"
        ].fillna(int(round(historical_hours.median())))

    numeric_cols = [
        "amount",
        "transaction_hour",
        "foreign_transaction",
        "location_mismatch",
        "device_trust_score",
        "velocity_last_24h",
        "cardholder_age",
    ]
    for col in numeric_cols:
        if col in combined_data.columns:
            combined_data[col] = pd.to_numeric(
                combined_data[col].replace({True: 1, False: 0}),
                errors="coerce",
            ).astype("float64")

    combined_data["merchant_category"] = combined_data["merchant_category"].astype(str)

    features = combined_data[model_features].copy()
    if features.isna().any().any():
        missing_columns = features.columns[features.isna().any()].tolist()
        raise ValueError(
            f"Training features contain missing values: {missing_columns}"
        )


    preprocessor = artifacts["preprocessor"]
    transformed = preprocessor.transform(features)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    training_data = np.asarray(transformed, dtype=np.float32)

    if not np.isfinite(training_data).all():
        raise ValueError("Transformed training data contains invalid values.")

    model = tf.keras.models.load_model(MODEL_PATH)
    if training_data.shape[1] != model.input_shape[-1]:
        raise ValueError(
            "Training features do not match the saved model input dimension."
        )

    model.fit(
        training_data,
        training_data,
        epochs=10,
        batch_size=min(256, len(training_data)),
        shuffle=True,
        verbose=0,
    )

    reconstructed = model.predict(training_data, verbose=0)
    reconstruction_errors = np.mean(
        np.square(training_data - reconstructed),
        axis=1,
    )
    if not np.isfinite(reconstruction_errors).all():
        raise ValueError("Model training produced invalid reconstruction errors.")

    minimum_history = int(
        artifacts.get("minimum_account_history", MINIMUM_ACCOUNT_HISTORY)
    )
    global_threshold = float(
        np.percentile(reconstruction_errors[:len(original_data)], 99)
    )
    account_thresholds = calculate_account_thresholds(
        combined_data["account_no"],
        reconstruction_errors,
        minimum_history,
    )

    account_profiles = combined_data.groupby("account_no")["amount"].agg(
        transaction_count="count",
        mean_amount="mean",
        max_amount="max",
        person_range_lower=lambda values: values.quantile(0.05),
        person_range_upper=lambda values: values.quantile(0.95),
    )
    account_profiles["profile_trusted"] = (
        account_profiles["transaction_count"] >= minimum_history
    )
    account_profiles["autoencoder_threshold"] = account_thresholds.reindex(
        account_profiles.index
    ).fillna(global_threshold)

    artifacts["account_profiles"] = account_profiles
    artifacts["anomaly_threshold"] = global_threshold
    artifacts["threshold"] = global_threshold
    artifacts["minimum_account_history"] = minimum_history

    model.save(MODEL_PATH)
    joblib.dump(artifacts, ARTIFACT_PATH)

    return {
        "total_rows": len(combined_data),
        "new_rows": len(new_records),
        "threshold": round(global_threshold, 6),
    }

# add one more feature called delete all data from both prediction and transaction tabel