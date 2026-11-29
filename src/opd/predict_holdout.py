import joblib
import pandas as pd
from pathlib import Path
from src.opd.cleaning import load_params
from src.opd.train import FEATURES

def main():
    p = load_params()
    model = joblib.load("models/model.joblib")
    holdout = pd.read_csv(p["data"]["holdout"])
    preds = model.predict(holdout[FEATURES])
    out = Path("predictions/holdout_predictions.csv")
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame({"record_id": holdout["record_id"], "prediction": preds}).to_csv(out, index=False)
    print(f"Saved {len(preds)} predictions → {out}")

if __name__ == "__main__":
    main()
