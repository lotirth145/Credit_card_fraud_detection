from pathlib import Path
import tensorflow as tf
import joblib


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "artifacts" / "fraud_autoencoder.keras"
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "fraud_artifacts.joblib"


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return tf.keras.models.load_model(MODEL_PATH)


def load_artifacts():

    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(f"Artifacts not found: {ARTIFACT_PATH}")

    return joblib.load(ARTIFACT_PATH)