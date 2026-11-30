"""Export the cohort table, calibration points, and the repeated-CV sensitivity analysis."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from heart_failure_cox_first_fold import DATA_URL, fold_indices, predict_fold, read_cohort
from heart_failure_cox_validation import calibration_points, fold_scores, partitions


OUTPUT_DIR = Path(__file__).resolve().parent
STATUS_LABELS = {
    "death_by_day_90": "Death by day 90",
    "no_death_by_day_90": "No recorded death through day 90",
    "censored_before_day_90": "Censored before day 90",
}
FEATURES = [
    ("age", "Age, years", 1),
    ("ejection_fraction", "Left ventricular ejection fraction, %", 1),
    ("serum_sodium", "Serum sodium, mEq/L", 1),
    ("serum_creatinine", "Serum creatinine, mg/dL", 2),
    ("creatinine_phosphokinase", "Creatinine phosphokinase, µg/L", 0),
    ("platelets", "Platelets, CSV units", 0),
    ("sex", "Male sex", None),
    ("anaemia", "Anaemia", None),
    ("diabetes", "Diabetes", None),
    ("high_blood_pressure", "High blood pressure", None),
    ("smoking", "Smoking", None),
]


def summarize_features(group):
    summary = {}
    for feature, label, decimals in FEATURES:
        values = group[feature]
        if decimals is None:
            count = int(values.eq(1).sum())
            summary[label] = f"{count} ({count / len(group):.1%})"
        else:
            q1, median, q3 = values.quantile([0.25, 0.50, 0.75])
            summary[label] = f"{median:,.{decimals}f} [{q1:,.{decimals}f}, {q3:,.{decimals}f}]"
    return pd.Series(summary)


def table_one(patients, status):
    features = [feature for feature, _, _ in FEATURES]
    assert not patients[features].isna().any().any()
    groups = [(f"Overall (n={len(patients)})", patients)]
    for key, label in STATUS_LABELS.items():
        group = patients.loc[status.eq(key)]
        groups.append((f"{label} (n={len(group)})", group))
    return pd.DataFrame({label: summarize_features(group) for label, group in groups}).rename_axis("Feature")


def repeated_cv(patients, status):
    repetitions = []
    for seed in range(100, 120):
        folds = [
            patients.iloc[validation]
            for _, validation in fold_indices(patients, status, random_state=seed)
        ]
        assert pd.concat(folds).sort_index().index.equals(patients.index)
        losses = []
        for _, train, validation in partitions(folds):
            assert train.index.intersection(validation.index).empty
            predictions = predict_fold(train, validation)
            (brier_a, _), (brier_b, _) = fold_scores(train, predictions, include_auc=False)
            losses.append((len(validation), brier_a, brier_b))
        sizes, brier_a, brier_b = np.asarray(losses).T
        score_a = np.average(brier_a, weights=sizes)
        score_b = np.average(brier_b, weights=sizes)
        repetitions.append((seed, score_a, score_b, score_a - score_b))
    return pd.DataFrame(repetitions, columns=["split_seed", "brier_a", "brier_b", "delta_brier"])


def main():
    data_source = sys.argv[1] if len(sys.argv) > 1 else DATA_URL
    patients, status = read_cohort(data_source)

    table = table_one(patients, status)
    table.to_csv(OUTPUT_DIR / "heart_failure_table_1.csv")
    print(table.to_string(), flush=True)

    predictions = pd.read_csv(OUTPUT_DIR / "heart_failure_cox_oof_predictions.csv", index_col="uci_record")
    assert predictions.index.equals(patients.index)
    pd.testing.assert_series_equal(predictions[status.name], status)
    pd.testing.assert_frame_equal(predictions[["time", "DEATH_EVENT"]], patients[["time", "DEATH_EVENT"]])
    calibration = calibration_points(predictions)
    calibration.to_csv(OUTPUT_DIR / "heart_failure_cox_calibration_points.csv", index=False, float_format="%.12g")
    print(calibration.to_string(index=False, float_format=lambda value: f"{value:.6f}"), flush=True)

    sensitivity = repeated_cv(patients, status)
    sensitivity.to_csv(OUTPUT_DIR / "heart_failure_cox_repeated_cv.csv", index=False, float_format="%.12g")
    print(sensitivity.to_string(index=False, float_format=lambda value: f"{value:.8f}"), flush=True)
    delta = sensitivity["delta_brier"]
    print(delta.describe().to_string(float_format=lambda value: f"{value:.8f}"))
    print(f"Positive delta: {delta.gt(0).sum()}/{len(delta)}")


if __name__ == "__main__":
    main()
