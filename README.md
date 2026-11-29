# G091 - MP193: OPD Waiting Time (Kochi)

Group ID: G091
Problem ID: MP193

## Members
- S24CSEU0628 - ANANTSINGH
- S24CSEU0438 - SachinKaushik
- S24CSEU2579 - AmanSingh
- S24CSEU0698 - ARNAVJAIN

## About
MLOps pipeline to predict patient waiting time (`wait_min`) at Kochi District Hospital OPD, measured by MAE.

## Pipeline Overview

- `src/opd/data_checks.py` — Runs the seven data quality checks (`leaking_column`, `unit_mixup`, `sentinel_value`, `duplicate_rows`, `stuck_sensor`, `target_typos`, `spelling_variants`) against `data/raw/train.csv` and `data/raw/holdout_features.csv`.
- `src/opd/cleaning.py` — Applies configuration from `params.yaml` to deduplicate rows, replace sentinel `-1` in `lab_tests_pending`, null stuck `doctors_on_duty` readings (`2026-03-29` to `2026-04-19`), and correct `wait_min > 400` 10x typos.
- `src/opd/train.py` — Logs 4 candidate runs (Ridge, Random Forest x2, Gradient Boosting) to MLflow (`sqlite:///mlflow.db`) with `data_sha256` and `mae_cv`/`mae_later`, registers the best v1 model (`mp193-opd-wait-model`), and saves `models/model_v1.joblib`.
- `src/opd/monitor.py` — Computes 10-bin PSI per numeric feature between cleaned `train.csv` and `later.csv` (`distance_km` drifted most: `5.4191`) and v1 MAE by `wing` (`Annexe` worst served: `47.53`).
- `src/opd/retrain.py` — Retrains v2 on cleaned `train.csv` plus the earliest 70% of `later.csv`, compares v1 (`22.17`) vs v2 (`14.86`) on the last 30%, and promotes v2 to `@champion` (32.98% improvement >= 12% threshold).
- `src/opd/predict_holdout.py` — Generates `predictions/holdout_predictions.csv` (`record_id,prediction`) for all 250 rows in `data/raw/holdout_features.csv`.
- `reports/findings.yaml` — Recorded results for all seven data checks, MLflow tracking metadata, drift metrics, and retraining decision.

To reproduce the training/monitoring pipeline after pulling DVC-tracked CSVs (`dvc pull`):

```sh
python -m src.opd.data_checks
python -m src.opd.train
python -m src.opd.monitor
python -m src.opd.retrain
python -m src.opd.predict_holdout
```

## CI Workflow

`.github/workflows/ci.yml` runs on every `push` and `pull_request`:
1. Installs pinned dependencies from `requirements.txt` on Python 3.12 and runs `python -m pytest -v`.
2. Builds `mp193-api:1.0` from `Dockerfile` and smoke-tests `/health` and `/predict`.

## Run the API with Docker

Install Docker with Linux container support, then run from the repository root:

```sh
docker build -t mp193-api:1.0 .
docker run --rm --name mp193-api -p 127.0.0.1:8000:8000 mp193-api:1.0
```

Open http://127.0.0.1:8000/docs for interactive requests, or
http://127.0.0.1:8000/health for `{"status":"ok"}`. The root `/` has no route.
Stop the foreground container with Ctrl+C.

The image includes the committed `models/model.joblib` and installs the existing
pinned requirements before copying the API. It runs as a non-root user and writes
prediction logs as JSON to stdout. Raw data, virtual environments, and MLflow
databases are excluded from the build context. Training is not needed to serve
the saved model.

### Test a prediction

In `/docs`, expand `POST /predict`, select **Try it out**, and use:

```json
{
  "patients_ahead": 50,
  "doctors_on_duty": 6,
  "arrival_hour": 11,
  "avg_consult_min": 10.5,
  "lab_tests_pending": 15,
  "distance_km": 20.0,
  "department": "General",
  "wing": "Old Wing"
}
```

A valid request returns HTTP 200 with a numeric `prediction`. Changing
`distance_km` to 71 or `lab_tests_pending` to -1 returns HTTP 422. Boundary values
70 and 0 are accepted. Missing or extra fields return HTTP 422. Each successful
prediction writes a JSON log line.

In another terminal, inspect container health and logs:

```sh
docker inspect --format '{{.State.Health.Status}}' mp193-api
docker logs mp193-api
```

The Docker health check uses `/health`; use a real `/predict` request to verify
model loading as well.

## Run the API with Kubernetes (Optional)

If you have a local Kubernetes cluster (e.g., minikube, kind, or Docker Desktop)
and `kubectl` configured, first build the `mp193-api:1.0` image as shown above
(and load it into your cluster if required, e.g. `minikube image load mp193-api:1.0`
or `kind load docker-image mp193-api:1.0`).

Apply the manifests in `k8s/`:

```sh
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

Wait for both replicas to become ready and check the service:

```sh
kubectl rollout status deployment/mp193-api
kubectl get pods -l app=mp193-api
kubectl get svc mp193-svc
```

Forward the service port (`80` -> `8000`) to test locally:

```sh
kubectl port-forward svc/mp193-svc 8000:80
```

Then open http://127.0.0.1:8000/health or http://127.0.0.1:8000/docs as above.
To remove the Kubernetes resources:

```sh
kubectl delete -f k8s/
```

## Run the existing tests without raw CSVs

```sh
python -m pip install -r requirements.txt
python -m pytest -q
```

The API tests substitute a small dummy model and the cleaning tests construct
their own data. The tests do not require `train.csv` or `later.csv`.
