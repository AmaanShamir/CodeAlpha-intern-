import joblib
from pathlib import Path


def save_model(model, path):
    """
    Save trained ML model to disk
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path):
    """
    Load trained ML model from disk
    """
    return joblib.load(path)

