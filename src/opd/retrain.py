from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error

from src.opd.cleaning import clean_train, load_params
from src.opd.train import FEATURES, TARGET, build_pipeline, sha256_of

PROMOTE_THRESHOLD = 0.12


def best_v1_config(client, experiment_name):
    exp = client.get_experiment_by_name(experiment_name)
    runs = client.search_runs(exp.experiment_id, order_by=["metrics.mae_cv ASC"], max_results=1)
    params = runs[0].data.params
    cfg = {"model": params["model"]}
    for k in ("alpha", "n_estimators", "max_depth", "learning_rate"):
        if k in params:
            cfg[k] = float(params[k]) if "." in params[k] else int(params[k])
    return cfg


def main():
    p = load_params()
    t, m = p["training"], p["mlflow"]

    mlflow.set_tracking_uri(m["tracking_uri"])
    client = MlflowClient()
    mlflow.set_experiment(m["experiment_name"])

    train_clean = clean_train(pd.read_csv(p["data"]["train"]), p)
    later = pd.read_csv(p["data"]["later"]).sort_values("date").reset_index(drop=True)

    split = int(len(later) * 0.7)
    later_train, check = later.iloc[:split], later.iloc[split:]
    X_check, y_check = check[FEATURES], check[TARGET]

    v1_path = Path("models/model_v1.joblib")
    v1 = joblib.load(v1_path if v1_path.exists() else "models/model.joblib")
    mae_v1 = mean_absolute_error(y_check, v1.predict(X_check))
    print(f"v1 MAE on check: {mae_v1:.2f}")

    combined = pd.concat([train_clean, later_train], ignore_index=True)
    cfg = best_v1_config(client, m["experiment_name"])
    sha = sha256_of(p["data"]["train"])

    with mlflow.start_run(run_name="v2_retrain") as run:
        mlflow.log_param("data_sha256", sha)
        mlflow.log_params({**cfg, "train_rows": len(combined)})

        pipe_v2 = build_pipeline(cfg, t["seed"])
        pipe_v2.fit(combined[FEATURES], combined[TARGET])

        mae_v2 = mean_absolute_error(y_check, pipe_v2.predict(X_check))
        mlflow.log_metrics({"mae_v1_check": mae_v1, "mae_v2_check": mae_v2})
        print(f"v2 MAE on check: {mae_v2:.2f}")

        improvement = (mae_v1 - mae_v2) / mae_v1
        promote = improvement >= PROMOTE_THRESHOLD
        mlflow.log_metric("improvement_pct", round(improvement * 100, 2))
        print(f"Improvement: {improvement * 100:.1f}%  →  {'PROMOTE v2' if promote else 'KEEP v1'}")

        mlflow.sklearn.log_model(pipe_v2, name="model", serialization_format="cloudpickle")
        mv = mlflow.register_model(f"runs:/{run.info.run_id}/model", m["registered_model_name"])

        if promote:
            client.set_registered_model_alias(m["registered_model_name"], m["champion_alias"], mv.version)
            joblib.dump(pipe_v2, "models/model.joblib")
            print(f"v2 → version {mv.version} promoted to @{m['champion_alias']}")
        else:
            print(f"v2 → version {mv.version} registered, @{m['champion_alias']} unchanged")

    return {"mae_v1": mae_v1, "mae_v2": mae_v2, "promote": promote}


if __name__ == "__main__":
    main()
