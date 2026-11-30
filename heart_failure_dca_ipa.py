"""Evaluate 90-day net benefit and scaled Brier scores on the original OOF predictions."""

from pathlib import Path
import sys

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import CensoredData, ecdf
from sksurv.metrics import brier_score
from sksurv.nonparametric import CensoringDistributionEstimator

from heart_failure_cox_first_fold import DATA_URL, HORIZON, OUTCOME_COLUMNS, fold_indices, read_cohort
from heart_failure_cox_validation import RISK_COLUMNS, censoring_outcome


HERE = Path(__file__).resolve().parent
THRESHOLDS = np.arange(5, 41) / 100


def fold_ipcw(train, test):
    censoring = CensoringDistributionEstimator().fit(censoring_outcome(train))
    # Use the same day-90 boundary as the prespecified IPCW Brier score.
    case = (test["DEATH_EVENT"].eq(1) & test["time"].le(HORIZON)).to_numpy()
    control = test["time"].gt(HORIZON).to_numpy()
    case_weight = np.zeros(len(test))
    case_weight[case] = 1 / censoring.predict_proba(test["time"].to_numpy()[case])
    control_weight = control / censoring.predict_proba([HORIZON])[0]
    return case_weight, control_weight


def null_survival_probability(train):
    follow_up = CensoredData.right_censored(train["time"], censored=train["DEATH_EVENT"].eq(0))
    return float(ecdf(follow_up).sf.evaluate(HORIZON))


def fold_evaluation(cohort, status, predictions):
    weighted_outcomes = predictions[RISK_COLUMNS].copy()
    fold_losses = []
    for fold_number, (train_rows, test_rows) in enumerate(fold_indices(cohort, status), start=1):
        train = cohort.iloc[train_rows]
        test = predictions.iloc[test_rows]
        assert test["fold"].eq(fold_number).all()
        train_y = censoring_outcome(train)
        test_y = censoring_outcome(test, for_validation=True)
        case_weight, control_weight = fold_ipcw(train, test)
        weighted_outcomes.loc[test.index, "case_weight"] = case_weight
        weighted_outcomes.loc[test.index, "control_weight"] = control_weight

        # The benchmark assigns one risk to everyone in the fold and is fitted
        # only on training patients, just like models A and B.
        null_survival = null_survival_probability(train)
        survival_estimates = [np.full(len(test), null_survival), *[1 - test[col] for col in RISK_COLUMNS]]
        losses = [brier_score(train_y, test_y, estimated, [HORIZON])[1][0] for estimated in survival_estimates]
        fold_losses.append([len(test), *losses])

    sizes, *loss_columns = np.asarray(fold_losses).T
    scores = np.average(np.asarray(loss_columns), weights=sizes, axis=1)
    for score, column in zip(scores[1:], RISK_COLUMNS):
        risk = weighted_outcomes[column]
        direct_brier = (
            (1 - risk) ** 2 * weighted_outcomes["case_weight"]
            + risk ** 2 * weighted_outcomes["control_weight"]
        ).mean()
        np.testing.assert_allclose(score, direct_brier, rtol=1e-12)
    ipa = pd.DataFrame({
        "model": ["Training-fold Kaplan–Meier benchmark", "A", "B"],
        "ipcw_brier_90": scores,
        "ipa_percent": 100 * (1 - scores / scores[0]),
    })
    return weighted_outcomes, ipa


def decision_curves(weighted):
    threshold_odds = THRESHOLDS / (1 - THRESHOLDS)
    case = weighted["case_weight"].to_numpy()
    control = weighted["control_weight"].to_numpy()
    utility = case[:, None] - control[:, None] * threshold_odds
    result = pd.DataFrame({
        "threshold": THRESHOLDS,
        "act_all": utility.mean(axis=0),
        "act_none": 0.0,
    })
    for label, column in zip(("model_a", "model_b"), RISK_COLUMNS):
        act = weighted[column].to_numpy()[:, None] >= THRESHOLDS
        result[label] = (act * utility).mean(axis=0)
    result["delta_b_minus_a"] = result["model_b"] - result["model_a"]
    return result


def plot_curves(curves):
    figure = Figure(figsize=(11, 4.8), layout="constrained")
    FigureCanvasAgg(figure)
    overall, incremental = figure.subplots(1, 2)
    x = curves["threshold"]
    blue, orange = "#176284", "#a74a22"
    overall.plot(x, 100 * curves["model_a"], color=blue, linewidth=2, label="A · Age + ejection fraction")
    overall.plot(x, 100 * curves["model_b"], color=orange, linewidth=2, label="B · Adds sodium + creatinine")
    overall.plot(x, 100 * curves["act_all"], "--", color="#616b72", label="Act on all")
    overall.axhline(0, color="#30363a", linestyle=":", label="Act on none")
    overall.set(title="Net benefit by risk threshold", ylabel="Net benefit per 100 patients")
    overall.legend(loc="lower left", frameon=False, fontsize=9)

    incremental.axhline(0, color="#646f76", linestyle=":")
    incremental.plot(x, 100 * curves["delta_b_minus_a"], color=orange, linewidth=2)
    incremental.set(title="Incremental net benefit of model B", ylabel="B − A, per 100 patients")
    for ax in (overall, incremental):
        ax.set(xlim=(0.05, 0.40), xticks=np.arange(5, 41, 5) / 100, xlabel="90-day risk threshold")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e3eaf0")
        ax.set_axisbelow(True)
    figure.suptitle("Exploratory IPCW decision curves · 299 patients", fontsize=15)
    figure.savefig(HERE / "heart_failure_90day_dca.png", dpi=200, facecolor="white")


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else DATA_URL
    cohort, status = read_cohort(source)
    predictions = pd.read_csv(HERE / "heart_failure_cox_oof_predictions.csv", index_col="uci_record")
    pd.testing.assert_frame_equal(predictions[OUTCOME_COLUMNS], cohort[OUTCOME_COLUMNS])
    assert predictions[RISK_COLUMNS].apply(lambda risk: risk.between(0, 1).all()).all()
    weighted, ipa = fold_evaluation(cohort, status, predictions)
    curves = decision_curves(weighted)
    ipa.to_csv(HERE / "heart_failure_90day_ipa.csv", index=False, float_format="%.12g")
    curves.to_csv(HERE / "heart_failure_90day_dca.csv", index=False, float_format="%.12g")
    plot_curves(curves)
    print(ipa.to_string(index=False, float_format=lambda value: f"{value:.8f}"))
    print(curves.loc[curves["threshold"].isin([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40])].to_string(
        index=False, float_format=lambda value: f"{value:.6f}"
    ))
    print(curves["delta_b_minus_a"].describe().to_string())
    print(f"Thresholds with B > A: {curves['delta_b_minus_a'].gt(0).sum()}/{len(curves)}")


if __name__ == "__main__":
    main()
