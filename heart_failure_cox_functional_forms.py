"""Compare prespecified candidate biomarker forms on identical five-fold splits."""

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sksurv.metrics import brier_score

from heart_failure_cox_first_fold import (
    BASELINE_FEATURES, DATA_URL, HORIZON, OUTCOME_COLUMNS,
    fit_cox, fold_indices, predict_day90, read_cohort,
)
from heart_failure_cox_validation import censoring_outcome, partitions


HERE = Path(__file__).resolve().parent
MARKERS = ["serum_sodium", "serum_creatinine"]
FORMS = ["linear", "log", "rcs3"]


def restricted_cubic_extra(values, knots):
    low, middle, high = knots
    assert low < middle < high
    left, mid, right = (np.maximum(values - knot, 0) ** 3 for knot in knots)
    return (left - mid * (high - low) / (high - middle) + right * (middle - low) / (high - middle)) / (high - low) ** 2


def transform(training, data, forms):
    design = data[BASELINE_FEATURES].copy()
    for marker, form in zip(MARKERS, forms):
        values = data[marker].to_numpy()
        if form == "log":
            assert (values > 0).all()
            design[marker] = np.log(values)
        else:
            design[marker] = values
        if form == "rcs3":
            knots = training[marker].quantile([0.10, 0.50, 0.90]).to_numpy()
            design[f"{marker}_nonlinear"] = restricted_cubic_extra(values, knots)
    return design


def fit_form(training, forms):
    design = transform(training, training, forms)
    return fit_cox(design.join(training[OUTCOME_COLUMNS]))


def compare(cohort, status):
    folds = [cohort.iloc[rows] for _, rows in fold_indices(cohort, status)]
    rows = []
    for forms in product(FORMS, repeat=2):
        full = fit_form(cohort, forms)
        total_loss = 0.0
        for _, train, validation in partitions(folds):
            model = fit_form(train, forms)
            predictors = transform(train, validation, forms)
            risks = predict_day90(model, predictors)
            train_y = censoring_outcome(train)
            test_y = censoring_outcome(validation, for_validation=True)
            loss = brier_score(train_y, test_y, 1 - risks, [HORIZON])[1][0]
            total_loss += len(validation) * loss
        rows.append((*forms, len(full.params_), full.log_likelihood_, full.AIC_partial_, total_loss / len(cohort)))

    columns = ["sodium_form", "creatinine_form", "parameters", "partial_loglik", "partial_aic", "oof_brier_90"]
    comparison = pd.DataFrame(rows, columns=columns)
    linear = comparison.iloc[0]
    comparison["brier_minus_linear_linear"] = comparison["oof_brier_90"] - linear["oof_brier_90"]
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.7f}"))
    for marker, candidate in [("sodium", ("rcs3", "linear")), ("creatinine", ("linear", "rcs3"))]:
        spline = comparison.loc[comparison["sodium_form"].eq(candidate[0]) & comparison["creatinine_form"].eq(candidate[1])].iloc[0]
        lr = 2 * (spline["partial_loglik"] - linear["partial_loglik"])
        print(f"{marker}: spline vs linear likelihood-ratio chi-square={lr:.6f}, p={chi2.sf(lr, df=1):.6f}")
    return comparison


if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else DATA_URL
    patients, status = read_cohort(source)
    comparison = compare(patients, status)
    comparison.to_csv(HERE / "heart_failure_cox_functional_forms.csv", index=False, float_format="%.12g")
