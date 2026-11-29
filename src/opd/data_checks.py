import pandas as pd
import yaml

TRAIN = "data/raw/train.csv"
HOLDOUT = "data/raw/holdout_features.csv"
LATER = "data/raw/later.csv"

NUM_COLS = [
    "patients_ahead",
    "doctors_on_duty",
    "arrival_hour",
    "avg_consult_min",
    "lab_tests_pending",
    "distance_km",
]
CAT_COLS = ["department", "wing"]
TARGET = "wait_min"


def load(path=TRAIN):
    return pd.read_csv(path)


def check_leaking_column(df, holdout):
    print("\n== 1. LEAKING COLUMN ==")
    extra_cols = sorted((set(df.columns) - set(holdout.columns)) - {TARGET})
    print("In train but not in holdout (excluding target):", extra_cols)
    num_cols = [c for c in df.select_dtypes(include="number").columns if c != TARGET]
    print("Correlation with wait_min:")
    print(df[num_cols].corrwith(df[TARGET]))

    present = len(extra_cols) > 0
    return {
        "present": present,
        "column": extra_cols[0] if present else None,
    }


def check_unit_mixup(df):
    print("\n== 2. UNIT MIXUP (per wing) ==")
    stats = df.groupby("wing")[NUM_COLS].agg(["min", "mean", "max"])
    print(stats.T)

    present = False
    mixup_col = None
    mixup_wing = None
    mixup_factor = None

    for col in NUM_COLS:
        means = df.groupby("wing")[col].mean()
        if len(means) < 2:
            continue
        overall_median_mean = means.median()
        if overall_median_mean == 0:
            continue
        for wing, val in means.items():
            ratio = val / overall_median_mean
            if ratio >= 5.0 or ratio <= 0.2:
                present = True
                mixup_col = col
                mixup_wing = str(wing)
                mixup_factor = round(float(ratio), 4) if ratio >= 1 else round(float(ratio), 6)
                break
        if present:
            break

    return {
        "present": present,
        "column": mixup_col,
        "group_value": mixup_wing,
        "factor": mixup_factor,
    }


def check_sentinel(df):
    print("\n== 3. SENTINEL VALUES ==")
    best = None
    for c in NUM_COLS:
        vc = df[c].value_counts()
        print(f"\n{c}:")
        print(vc.head(3))

        neg = df[df[c] < 0][c]
        if not neg.empty:
            val = neg.value_counts().index[0]
            cnt = int((df[c] == val).sum())
            val_py = int(val) if float(val).is_integer() else float(val)
            if best is None or cnt > best["count"]:
                best = {
                    "present": True,
                    "column": c,
                    "value": val_py,
                    "count": cnt,
                }

    if best is None:
        return {"present": False, "column": None, "value": None, "count": None}
    return best


def check_duplicates(df):
    print("\n== 4. DUPLICATES ==")
    count = int(df.duplicated().sum())
    print("Extra copies:", count)
    return {
        "present": count > 0,
        "count": count,
    }


def check_stuck_sensor(df):
    print("\n== 5. STUCK SENSOR ==")
    d = df.drop_duplicates().sort_values(["date", "record_id"]).reset_index(drop=True)
    longest_overall = None

    for c in NUM_COLS:
        print(f"\n{c}: top repeated values")
        print(d[c].value_counts().head(2))

        run_id = (d[c] != d[c].shift()).cumsum()
        runs = d.groupby(run_id).agg(
            value=(c, "first"),
            rows=(c, "size"),
            start=("date", "min"),
            end=("date", "max"),
        )
        top_runs = runs.sort_values("rows", ascending=False).head(2)
        print(f"{c} longest runs:")
        print(top_runs)

        top = top_runs.iloc[0]
        if longest_overall is None or int(top["rows"]) > longest_overall["rows"]:
            longest_overall = {
                "column": c,
                "rows": int(top["rows"]),
                "start_date": str(top["start"]),
                "end_date": str(top["end"]),
            }

    if longest_overall and longest_overall["rows"] >= 20:
        return {
            "present": True,
            "column": longest_overall["column"],
            "start_date": longest_overall["start_date"],
            "end_date": longest_overall["end_date"],
        }
    return {
        "present": False,
        "column": None,
        "start_date": None,
        "end_date": None,
    }


def check_target_typos(df):
    print("\n== 6. TARGET TYPOS ==")
    sorted_vals = df[TARGET].sort_values()
    print(sorted_vals.tail(25).values)

    threshold = max(400.0, float(df[TARGET].quantile(0.95)) * 3.0)
    count = int((df[TARGET] > threshold).sum())
    print(f"Rows with {TARGET} > {threshold:.1f}:", count)
    return {
        "present": count > 0,
        "count": count if count > 0 else None,
    }


def check_spelling(df):
    print("\n== 7. SPELLING VARIANTS ==")
    for c in CAT_COLS:
        print(f"\n{c}:")
        print(df[c].value_counts())

    for c in CAT_COLS:
        raw_levels = df[c].dropna().astype(str).unique()
        norm_levels = df[c].dropna().astype(str).str.strip().str.lower().unique()
        if len(norm_levels) < len(raw_levels):
            return {
                "present": True,
                "column": c,
                "true_levels": int(len(norm_levels)),
            }

    return {
        "present": False,
        "column": None,
        "true_levels": None,
    }


def run_all_checks(train_path=TRAIN, holdout_path=HOLDOUT):
    df = load(train_path)
    holdout = load(holdout_path)

    findings = {
        "data_issues": {
            "leaking_column": check_leaking_column(df, holdout),
            "unit_mixup": check_unit_mixup(df),
            "sentinel_value": check_sentinel(df),
            "duplicate_rows": check_duplicates(df),
            "stuck_sensor": check_stuck_sensor(df),
            "target_typos": check_target_typos(df),
            "spelling_variants": check_spelling(df),
        }
    }

    print("\n== SUMMARY (findings_local.yaml data_issues) ==")
    print(yaml.safe_dump(findings, sort_keys=False))
    return findings


if __name__ == "__main__":
    run_all_checks()
