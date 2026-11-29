from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error

from src.opd.cleaning import clean_train, load_params
from src.opd.train import FEATURES, NUM_COLS, TARGET

V1_MODEL_PATH = Path("models/model_v1.joblib")
FALLBACK_MODEL_PATH = Path("models/model.joblib")


def compute_psi(expected, actual, bins=10, eps=1e-6):
    expected = pd.Series(expected).dropna().to_numpy(dtype=float)
    actual = pd.Series(actual).dropna().to_numpy(dtype=float)

    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    exp_pct = np.clip(exp_counts / len(expected), eps, None)
    act_pct = np.clip(act_counts / len(actual), eps, None)

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def load_v1_model():
    if V1_MODEL_PATH.exists():
        return joblib.load(V1_MODEL_PATH)
    return joblib.load(FALLBACK_MODEL_PATH)


def main():
    p = load_params()
    train_clean = clean_train(pd.read_csv(p["data"]["train"]), p)
    later = pd.read_csv(p["data"]["later"])

    psi_scores = {
        col: round(compute_psi(train_clean[col], later[col], bins=10), 4)
        for col in NUM_COLS
    }
    most_drifted = max(psi_scores, key=psi_scores.get)

    v1 = load_v1_model()
    preds = v1.predict(later[FEATURES])

    mae_by_group = {}
    for wing in ["Old Wing", "New Wing", "Annexe"]:
        mask = later["wing"] == wing
        mae_by_group[wing] = round(
            float(mean_absolute_error(later.loc[mask, TARGET], preds[mask])), 2
        )
    worst_group = max(mae_by_group, key=mae_by_group.get)

    monitoring = {
        "monitoring": {
            "psi": psi_scores,
            "most_drifted_feature": most_drifted,
            "mae_by_group": mae_by_group,
            "worst_served_group": worst_group,
        }
    }

    print(yaml.safe_dump(monitoring, sort_keys=False))
    return monitoring["monitoring"]


if __name__ == "__main__":
    main()
