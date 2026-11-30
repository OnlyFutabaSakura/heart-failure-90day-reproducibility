"""Compare the two Cox models at day 90 using fixed five-fold cross-validation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import CensoredData, ecdf
from sksurv.metrics import brier_score, cumulative_dynamic_auc
from sksurv.util import Surv

from heart_failure_cox_first_fold import DATA_URL, HORIZON, fold_indices, predict_fold, read_cohort

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


RISK_COLUMNS = ["risk_a_day_90", "risk_b_day_90"]
OUTPUT_DIR = Path(__file__).resolve().parent


def censoring_outcome(frame, *, for_validation=False):
    days = frame["time"]
    died = frame["DEATH_EVENT"].eq(1)
    if for_validation:
        # Keep day 90 and the distinction between <=90 and >90. Only the
        # horizon matters here, so late follow-up need not extend beyond training support.
        died = died & days.le(HORIZON)
        days = days.clip(upper=HORIZON + 1)
    return Surv.from_arrays(died, days)


def fold_scores(train, predictions, *, include_auc):
    y_train = censoring_outcome(train)
    y_validation = censoring_outcome(predictions, for_validation=True)
    scores = []
    for column in RISK_COLUMNS:
        risks = predictions[column].to_numpy()
        _, brier = brier_score(y_train, y_validation, 1 - risks, [HORIZON])
        auc = np.nan
        if include_auc:
            auc = cumulative_dynamic_auc(y_train, y_validation, risks, [HORIZON])[0][0]
        scores.append((float(brier[0]), float(auc)))
    return scores


def partitions(folds):
    for index, validation in enumerate(folds):
        train = pd.concat(folds[:index] + folds[index + 1:])
        # Keep the original fitting order so this reproduces the pilot fold.
        yield index + 1, train.sort_index(kind="stable"), validation


def bootstrap_metrics(seed, folds):
    rng = np.random.default_rng(seed)
    # Resample patients within each original fold, keeping duplicate draws together.
    resampled = [fold.iloc[rng.integers(len(fold), size=len(fold))] for fold in folds]
    weighted_delta = 0.0
    fold_aucs = []
    for _, train, validation in partitions(resampled):
        assert train.index.intersection(validation.index).empty
        predictions = predict_fold(train, validation)
        (brier_a, auc_a), (brier_b, auc_b) = fold_scores(train, predictions, include_auc=True)
        weighted_delta += len(validation) * (brier_a - brier_b)
        fold_aucs.append((auc_a, auc_b))
    mean_auc_a, mean_auc_b = np.mean(fold_aucs, axis=0)
    return weighted_delta / sum(map(len, resampled)), mean_auc_a, mean_auc_b


def bootstrap_batch(seeds, folds):
    return [bootstrap_metrics(seed, folds) for seed in seeds]


def bootstrap_draws(folds, count):
    seeds = np.random.SeedSequence(2026).spawn(count)
    batches = [seeds[start:start + 25] for start in range(0, len(seeds), 25)]
    draws = []
    with ProcessPoolExecutor(max_workers=2) as executor:
        for batch in executor.map(bootstrap_batch, batches, [folds] * len(batches)):
            draws.extend(batch)
            if len(draws) % 250 == 0 or len(draws) == count:
                print(f"Bootstrap: {len(draws)}/{count}", flush=True)
    return pd.DataFrame(draws, columns=["delta_brier", "auc_a", "auc_b"])


def calibration_points(predictions):
    rows = []
    for column in RISK_COLUMNS:
        ordered = np.argsort(predictions[column].to_numpy(), kind="stable")
        for number, group in enumerate(np.array_split(ordered, 5), start=1):
            patients = predictions.iloc[group]
            outcome = CensoredData.right_censored(patients["time"], censored=patients["DEATH_EVENT"].eq(0))
            survival = ecdf(outcome).sf
            interval = survival.confidence_interval(method="log-log")
            rows.append({
                "risk_column": column,
                "quintile": number,
                "n": len(patients),
                "mean_predicted": patients[column].mean(),
                "observed_km": 1 - float(survival.evaluate(HORIZON)),
                "observed_lower": 1 - float(interval.high.evaluate(HORIZON)),
                "observed_upper": 1 - float(interval.low.evaluate(HORIZON)),
            })
    points = pd.DataFrame(rows)
    points["predicted_minus_observed"] = points["mean_predicted"] - points["observed_km"]
    return points


def calibration_plot(predictions):
    points = calibration_points(predictions)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.7), sharex=True, sharey=True, layout="constrained")
    for ax, column, title, color in zip(
        axes,
        RISK_COLUMNS,
        ["A · Age + ejection fraction", "B · Adds sodium + creatinine"],
        ["#155677", "#9e482d"],
    ):
        for point in points.loc[points["risk_column"].eq(column)].itertuples():
            ax.errorbar(
                point.mean_predicted, point.observed_km,
                yerr=[[point.observed_km - point.observed_lower], [point.observed_upper - point.observed_km]],
                color=color, fmt="o", capsize=4, zorder=3,
            )
        ax.plot([0, 1], [0, 1], linestyle="--", color="#89939b", linewidth=1.2)
        ax.set(title=title, xlabel="Mean predicted risk", xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(color="#e5ebef")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Observed risk (Kaplan–Meier)")
    fig.suptitle("90-day mortality calibration · Five-fold out-of-fold predictions", fontsize=15)
    fig.savefig(OUTPUT_DIR / "heart_failure_cox_calibration.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_source", nargs="?", default=DATA_URL)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    patients, status = read_cohort(args.data_source)
    folds = [patients.iloc[validation] for _, validation in fold_indices(patients, status)]
    prediction_tables = []
    metrics = []
    for index, train, validation in partitions(folds):
        assert train.index.intersection(validation.index).empty
        predictions = predict_fold(train, validation)
        (brier_a, auc_a), (brier_b, auc_b) = fold_scores(train, predictions, include_auc=True)
        predictions["fold"] = index
        prediction_tables.append(predictions)
        metrics.append((index, len(train), len(validation), brier_a, brier_b, auc_a, auc_b))
    predictions = pd.concat(prediction_tables).sort_index()
    predictions.insert(2, status.name, status)
    assert predictions.index.equals(patients.index)
    assert np.isfinite(predictions[RISK_COLUMNS]).to_numpy().all()
    assert ((predictions[RISK_COLUMNS] >= 0) & (predictions[RISK_COLUMNS] <= 1)).to_numpy().all()
    pilot_path = OUTPUT_DIR / "heart_failure_cox_first_fold.csv"
    if pilot_path.exists():
        pilot = pd.read_csv(pilot_path, index_col="uci_record")
        pd.testing.assert_frame_equal(
            predictions.loc[predictions["fold"].eq(1), pilot.columns], pilot, rtol=1e-10
        )
    predictions.to_csv(OUTPUT_DIR / "heart_failure_cox_oof_predictions.csv", float_format="%.12g")
    columns = ["fold", "n_train", "n_validation", "brier_a", "brier_b", "auc_a", "auc_b"]
    metrics = pd.DataFrame(metrics, columns=columns)
    brier_a, brier_b = np.average(metrics[["brier_a", "brier_b"]], weights=metrics["n_validation"], axis=0)
    print(metrics.to_string(index=False), flush=True)
    print(f"Brier A={brier_a:.8f}; B={brier_b:.8f}; A-B={brier_a - brier_b:.8f}", flush=True)
    print(f"Mean fold AUC A={metrics['auc_a'].mean():.8f}; B={metrics['auc_b'].mean():.8f}", flush=True)
    calibration_plot(predictions)

    if args.bootstrap:
        draws = bootstrap_draws(folds, args.bootstrap)
        draws.index = pd.RangeIndex(1, len(draws) + 1, name="draw")
        draws["delta_auc_b_minus_a"] = draws["auc_b"] - draws["auc_a"]
        draws.to_csv(OUTPUT_DIR / "heart_failure_cox_bootstrap.csv", float_format="%.12g")
        intervals = draws.quantile([0.025, 0.975])
        print(intervals.to_string(float_format=lambda value: f"{value:.8f}"), flush=True)


if __name__ == "__main__":
    main()
