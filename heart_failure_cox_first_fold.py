from pathlib import Path
import sys
import warnings

from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceError, ConvergenceWarning
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


DATA_URL = "https://archive.ics.uci.edu/static/public/519/heart+failure+clinical+records.zip"
HORIZON = 90
BASELINE_FEATURES = ["age", "ejection_fraction"]
EXTENDED_FEATURES = [*BASELINE_FEATURES, "serum_sodium", "serum_creatinine"]
OUTCOME_COLUMNS = ["time", "DEATH_EVENT"]


def read_cohort(data_source):
    patients = pd.read_csv(data_source, compression="zip")
    # The public CSV has one row per patient and no patient ID column.
    patients.index = pd.RangeIndex(1, len(patients) + 1, name="uci_record")
    days = patients["time"]
    died = patients["DEATH_EVENT"].eq(1)
    status = pd.Series(
        np.select(
            [died & days.le(HORIZON), ~died & days.lt(HORIZON)],
            ["death_by_day_90", "censored_before_day_90"],
            default="no_death_by_day_90",
        ),
        index=patients.index,
        name="status_by_day_90",
    )

    return patients, status


def fold_indices(patients, status, *, random_state=42):
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state).split(patients, status)


def fit_cox(training):
    outcome = {"duration_col": "time", "event_col": "DEATH_EVENT"}
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            return CoxPHFitter().fit(training, **outcome)
        except (ConvergenceWarning, ConvergenceError):
            # A smaller Newton step can recover the same unpenalized fit.
            return CoxPHFitter().fit(
                training, **outcome, fit_options={"step_size": 0.3, "max_steps": 1000}
            )


def predict_day90(model, predictor_rows):
    # Evaluate the fitted step function at the last training time at or before day 90.
    day_90_hazard = model.baseline_cumulative_hazard_.loc[:HORIZON].iloc[-1, 0]
    relative_hazard = model.predict_partial_hazard(predictor_rows).to_numpy()
    return -np.expm1(-day_90_hazard * relative_hazard)


def predict_fold(train, validation):
    predictions = validation[OUTCOME_COLUMNS].copy()
    # Bootstrap samples can repeat a patient. Use positions for prediction so
    # repeated source row labels cannot affect pandas alignment.
    predictor_rows = validation.reset_index(drop=True)
    for label, features in [("a", BASELINE_FEATURES), ("b", EXTENDED_FEATURES)]:
        model = fit_cox(train[features + OUTCOME_COLUMNS])
        predictions[f"risk_{label}_day_90"] = predict_day90(model, predictor_rows[features])

    return predictions


def first_fold_predictions(data_source):
    patients, status = read_cohort(data_source)
    train_index, validation_index = next(fold_indices(patients, status))
    train = patients.iloc[train_index]
    validation = patients.iloc[validation_index]
    predictions = predict_fold(train, validation)
    predictions.insert(2, status.name, status.loc[validation.index])
    return train, validation, status, predictions


if __name__ == "__main__":
    data_source = sys.argv[1] if len(sys.argv) > 1 else DATA_URL
    train, validation, status, predictions = first_fold_predictions(data_source)
    output = Path(__file__).with_name("heart_failure_cox_first_fold.csv")
    predictions.to_csv(output, float_format="%.12g")
    print(f"Training: {len(train)} patients. Validation: {len(validation)} patients.")
    print(pd.crosstab(status, status.index.isin(validation.index)).rename(columns={False: "train", True: "validation"}))
    print(predictions.groupby("status_by_day_90", sort=False).head(1).to_string())
    print(f"Saved {output}")
