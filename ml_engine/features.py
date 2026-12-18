import numpy as np
import pandas as pd


BASE_NUMERICAL_FEATURES = (
    "amount",
    "transaction_hour",
    "foreign_transaction",
    "location_mismatch",
    "device_trust_score",
    "velocity_last_24h",
    "cardholder_age",
)
RELATIVE_NUMERICAL_FEATURES = (
    "amount_to_median_ratio",
    "amount_to_max_ratio",
    "personal_amount_zscore",
    "is_unusual_category",
)
CATEGORICAL_FEATURES = ("merchant_category",)
NUMERICAL_FEATURES = BASE_NUMERICAL_FEATURES
MODEL_FEATURES = (*NUMERICAL_FEATURES, *CATEGORICAL_FEATURES)
TRANSACTION_RATIO_THRESHOLD = 1.25


def build_account_profiles(transactions, minimum_history):
    grouped = transactions.groupby("account_no", sort=False)
    profiles = grouped["amount"].agg(
        transaction_count="count",
        mean_amount="mean",
        max_amount="max",
        median_amount="median",
        robust_spread=lambda amounts: (
            amounts.quantile(0.75) - amounts.quantile(0.25)
        ),
        person_range_lower=lambda amounts: amounts.quantile(0.05),
        person_range_upper=lambda amounts: amounts.quantile(0.95),
    )
    profiles["usual_categories"] = grouped["merchant_category"].agg(
        lambda categories: set(categories.astype(str))
    )
    profiles["profile_trusted"] = profiles["transaction_count"] >= minimum_history
    return profiles


def add_account_relative_features(transactions, account_profiles):
    account_numbers = transactions["account_no"].astype(str).to_numpy()
    profiles = account_profiles.reindex(account_numbers)
    if profiles["median_amount"].isna().any():
        raise ValueError("An account is missing its historical median amount.")

    amounts = pd.to_numeric(transactions["amount"], errors="raise").to_numpy(
        dtype=np.float64
    )
    medians = profiles["median_amount"].to_numpy(dtype=np.float64)
    maximums = profiles["max_amount"].to_numpy(dtype=np.float64)
    robust_spreads = profiles["robust_spread"].to_numpy(dtype=np.float64)
    if (
        not np.isfinite(amounts).all()
        or not np.isfinite(medians).all()
        or (medians <= 0).any()
        or not np.isfinite(maximums).all()
        or (maximums <= 0).any()
        or not np.isfinite(robust_spreads).all()
        or (robust_spreads < 0).any()
    ):
        raise ValueError("Account-relative amount statistics must be finite and valid.")
    if profiles["usual_categories"].isna().any():
        raise ValueError("An account is missing its usual merchant categories.")

    fallback_spreads = np.maximum(np.abs(medians) * 0.05, 1.0)
    zscore_scales = np.where(robust_spreads > 0, robust_spreads, fallback_spreads)
    zscores = np.divide(
        amounts - medians,
        zscore_scales,
        out=np.zeros_like(amounts),
    )
    categories = transactions["merchant_category"].astype(str).to_numpy()
    usual_categories = profiles["usual_categories"].to_numpy()

    result = transactions.copy()
    result["amount_to_median_ratio"] = amounts / medians
    result["amount_to_max_ratio"] = amounts / maximums
    result["personal_amount_zscore"] = zscores
    result["is_unusual_category"] = np.fromiter(
        (category not in usual for category, usual in zip(categories, usual_categories)),
        dtype=np.float64,
        count=len(transactions),
    )
    return result


def is_ratio_anomaly(amount_to_max_ratio):
    return bool(amount_to_max_ratio > TRANSACTION_RATIO_THRESHOLD)


def should_suppress_autoencoder_anomaly(
    amount,
    max_amount,
    is_unusual_category,
    foreign_transaction,
    location_mismatch,
    device_trust_score,
):
    return bool(
        amount <= max_amount
        and not is_unusual_category
        and foreign_transaction == 0
        and location_mismatch == 0
        and device_trust_score >= 40
    )
