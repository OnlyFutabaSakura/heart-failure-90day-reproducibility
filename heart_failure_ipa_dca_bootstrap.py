"""Refit both Cox models in each of 1,000 paired five-fold bootstrap samples."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from heart_failure_cox_first_fold import DATA_URL, fold_indices, predict_fold, read_cohort
from heart_failure_cox_validation import RISK_COLUMNS, partitions
from heart_failure_dca_ipa import fold_ipcw, null_survival_probability


HERE = Path(__file__).resolve().parent
KEY_THRESHOLDS = np.array([0.15, 0.30])
THRESHOLD_ODDS = KEY_THRESHOLDS / (1 - KEY_THRESHOLDS)
COLUMNS = [
    "delta_brier_a_minus_b",
    "delta_ipa_b_minus_a_percentage_points",
    "delta_nb_b_minus_a_15_per_100",
    "delta_nb_b_minus_a_30_per_100",
]


def evaluate_folds(folds):
    n_patients = sum(map(len, folds))
    brier_sum = np.zeros(3)
    net_benefit_sum = np.zeros(2)
    for _, train, validation in partitions(folds):
        assert train.index.intersection(validation.index).empty
        predictions = predict_fold(train, validation)
        case_weight, control_weight = fold_ipcw(train, validation)
        risk = predictions[RISK_COLUMNS].to_numpy()
        scores = np.column_stack([np.full(len(risk), 1 - null_survival_probability(train)), risk])
        losses = case_weight[:, None] * (1 - scores) ** 2 + control_weight[:, None] * scores ** 2
        brier_sum += losses.sum(axis=0)

        act_a = risk[:, 0, None] >= KEY_THRESHOLDS
        act_b = risk[:, 1, None] >= KEY_THRESHOLDS
        utilities = case_weight[:, None] - THRESHOLD_ODDS * control_weight[:, None]
        net_benefit_sum += ((act_b.astype(float) - act_a) * utilities).sum(axis=0)

    null, brier_a, brier_b = brier_sum / n_patients
    delta_brier = brier_a - brier_b
    return [delta_brier, 100 * delta_brier / null, *(100 * net_benefit_sum / n_patients)]


def resample(seed, folds):
    rng = np.random.default_rng(seed)
    # Resample within the original validation folds so duplicates remain together.
    sampled = [fold.iloc[rng.integers(len(fold), size=len(fold))] for fold in folds]
    return evaluate_folds(sampled)


def evaluate_batch(seeds, folds):
    return [resample(seed, folds) for seed in seeds]


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else DATA_URL
    cohort, status = read_cohort(source)
    folds = [cohort.iloc[validation] for _, validation in fold_indices(cohort, status)]
    estimate = pd.Series(evaluate_folds(folds), index=COLUMNS)
    print(estimate.to_string(), flush=True)

    seeds = np.random.SeedSequence(2026).spawn(1000)
    batches = [seeds[start:start + 25] for start in range(0, len(seeds), 25)]
    values = []
    with ProcessPoolExecutor(max_workers=2) as executor:
        for batch in executor.map(evaluate_batch, batches, [folds] * len(batches)):
            values.extend(batch)
            if len(values) % 250 == 0:
                print(f"Bootstrap: {len(values)}/{len(seeds)}", flush=True)

    draws = pd.DataFrame(values, columns=COLUMNS, index=pd.RangeIndex(1, 1001, name="draw"))
    assert np.isfinite(draws.to_numpy()).all()
    primary_draws = HERE / "heart_failure_cox_bootstrap.csv"
    if primary_draws.exists():
        expected = pd.read_csv(primary_draws, index_col="draw")["delta_brier"]
        np.testing.assert_allclose(draws[COLUMNS[0]], expected, rtol=0, atol=1e-12)
    draws.to_csv(HERE / "heart_failure_ipa_dca_bootstrap_draws.csv", float_format="%.12g")
    intervals = pd.DataFrame({
        "estimate": estimate,
        "lower_95": draws.quantile(0.025),
        "upper_95": draws.quantile(0.975),
    }).rename_axis("contrast")
    intervals.to_csv(HERE / "heart_failure_ipa_dca_bootstrap_summary.csv", float_format="%.12g")
    print(intervals.to_string(float_format=lambda value: f"{value:.8f}"), flush=True)


if __name__ == "__main__":
    main()
