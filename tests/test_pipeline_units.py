import numpy as np
import pandas as pd
import pytest

from src.opd.data_checks import (
    check_duplicates,
    check_leaking_column,
    check_sentinel,
    check_spelling,
    check_stuck_sensor,
    check_target_typos,
    check_unit_mixup,
)
from src.opd.monitor import compute_psi
from src.opd.train import FEATURES, build_pipeline


def _base_df(n=24):
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "record_id": [f"R{i:03d}" for i in range(n)],
        "date": pd.date_range("2026-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "patients_ahead": rng.integers(5, 60, size=n),
        "doctors_on_duty": rng.integers(2, 10, size=n),
        "arrival_hour": rng.integers(8, 18, size=n),
        "avg_consult_min": np.round(rng.uniform(5.0, 18.0, size=n), 1),
        "lab_tests_pending": rng.integers(0, 25, size=n),
        "distance_km": np.round(rng.uniform(1.0, 40.0, size=n), 1),
        "department": rng.choice(["General", "Paediatrics", "Orthopaedics"], size=n),
        "wing": rng.choice(["Old Wing", "New Wing", "Annexe"], size=n),
        "wait_min": np.round(rng.uniform(20.0, 140.0, size=n), 1),
    })


def test_compute_psi_identical_near_zero():
    s = np.linspace(1.0, 100.0, 200)
    assert compute_psi(s, s, bins=10) < 1e-6


def test_compute_psi_shifted_distribution_positive():
    expected = np.linspace(0.0, 40.0, 200)
    actual = np.linspace(30.0, 70.0, 200)
    assert compute_psi(expected, actual, bins=10) > 0.5


def test_compute_psi_constant_and_nan_safe():
    expected = pd.Series([5.0, 5.0, np.nan, 5.0])
    actual = pd.Series([5.0, np.nan, 5.0])
    assert compute_psi(expected, actual, bins=10) == 0.0


@pytest.mark.parametrize("cfg", [
    {"model": "ridge", "alpha": 1.0},
    {"model": "random_forest", "n_estimators": 10, "max_depth": 4},
    {"model": "gradient_boosting", "n_estimators": 10, "learning_rate": 0.1, "max_depth": 2},
])
def test_build_pipeline_handles_nans_and_unseen_categories(cfg):
    df = _base_df(20)
    df.loc[0, "doctors_on_duty"] = np.nan
    df.loc[1, "lab_tests_pending"] = np.nan

    pipe = build_pipeline(cfg, seed=42)
    pipe.fit(df[FEATURES], df["wait_min"])

    test_row = df[FEATURES].iloc[[0]].copy()
    test_row["wing"] = "Future Wing"
    preds = pipe.predict(test_row)
    assert preds.shape == (1,)
    assert np.isfinite(preds[0])


def test_build_pipeline_unknown_model_raises():
    with pytest.raises(ValueError, match="unknown model"):
        build_pipeline({"model": "xgboost"}, seed=42)


def test_data_checks_detect_and_clear_issues():
    train = _base_df(25)
    holdout = train.drop(columns=["wait_min"]).copy()

    assert check_leaking_column(train, holdout) == {"present": False, "column": None}
    leaked = train.copy()
    leaked["exit_time"] = leaked["wait_min"] + 1
    assert check_leaking_column(leaked, holdout) == {"present": True, "column": "exit_time"}

    assert check_unit_mixup(train)["present"] is False
    mixed = train.copy()
    mixed.loc[mixed["wing"] == "Annexe", "distance_km"] *= 1000
    assert check_unit_mixup(mixed)["present"] is True
    assert check_unit_mixup(mixed)["column"] == "distance_km"

    assert check_sentinel(train)["present"] is False
    sent = train.copy()
    sent.loc[:2, "lab_tests_pending"] = -1
    assert check_sentinel(sent) == {
        "present": True, "column": "lab_tests_pending", "value": -1, "count": 3
    }

    assert check_duplicates(train) == {"present": False, "count": 0}
    duped = pd.concat([train, train.iloc[:2]], ignore_index=True)
    assert check_duplicates(duped) == {"present": True, "count": 2}

    assert check_stuck_sensor(train)["present"] is False
    stuck = train.copy()
    stuck.loc[2:22, "doctors_on_duty"] = 8
    stuck_res = check_stuck_sensor(stuck)
    assert stuck_res["present"] is True
    assert stuck_res["column"] == "doctors_on_duty"

    assert check_target_typos(train) == {"present": False, "count": None}
    typos = train.copy()
    typos.loc[0:1, "wait_min"] = [900.0, 1100.0]
    assert check_target_typos(typos) == {"present": True, "count": 2}

    assert check_spelling(train)["present"] is False
    spelled = train.copy()
    spelled.loc[0, "department"] = " general "
    assert check_spelling(spelled)["present"] is True
    assert check_spelling(spelled)["column"] == "department"
