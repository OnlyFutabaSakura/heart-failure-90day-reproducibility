"""Run the administrative-censoring analysis with the original folds and 20 repeat splits."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sksurv.metrics import brier_score, cumulative_dynamic_auc

from heart_failure_cox_first_fold import DATA_URL, HORIZON, fold_indices, read_cohort
from heart_failure_cox_validation import censoring_outcome
from heart_failure_dca_ipa import fold_ipcw


HERE = Path(__file__).resolve().parent
SEEDS = [42, *range(100, 120)]
KINDS = ["ph", "interaction"]


def fold_plan(cohort, status):
    rows = []
    for seed in SEEDS:
        for fold, (_, validation_rows) in enumerate(fold_indices(cohort, status, random_state=seed), start=1):
            rows.append(pd.DataFrame({
                "seed": seed, "fold": fold, "uci_record": cohort.index[validation_rows],
            }))
    return pd.concat(rows, ignore_index=True)


def evaluate(cohort, predictions):
    rows = []
    for (seed, fold), held_out in predictions.groupby(["seed", "fold"]):
        validation = cohort.loc[held_out["uci_record"]]
        train = cohort.drop(index=validation.index)
        # Use original observed follow-up for the scoring weights and outcome.
        # Administrative censoring was imposed on the model fitting only.
        survival_train = censoring_outcome(train)
        survival_valid = censoring_outcome(validation, for_validation=True)
        case_weight, control_weight = fold_ipcw(train, validation)

        for kind in KINDS:
            row = {"seed": seed, "fold": fold, "n_validation": len(validation), "specification": kind}
            for name in ["a", "b"]:
                risk = held_out[f"risk_{kind}_{name}"].to_numpy()
                loss = np.mean(case_weight * (1 - risk) ** 2 + control_weight * risk ** 2)
                official = brier_score(survival_train, survival_valid, 1 - risk, [HORIZON])[1][0]
                np.testing.assert_allclose(loss, official, rtol=1e-12)
                row[f"brier_{name}"] = loss
                row[f"auc_{name}"] = cumulative_dynamic_auc(
                    survival_train, survival_valid, risk, [HORIZON]
                )[0][0]
            rows.append(row)
    scores = pd.DataFrame(rows)

    summary = []
    for (seed, kind), group in scores.groupby(["seed", "specification"]):
        brier_a, brier_b = np.average(group[["brier_a", "brier_b"]], weights=group["n_validation"], axis=0)
        auc_a, auc_b = group[["auc_a", "auc_b"]].mean()
        summary.append({
            "seed": seed, "specification": kind, "brier_a": brier_a, "brier_b": brier_b,
            "delta_brier_a_minus_b": brier_a - brier_b, "auc_a": auc_a, "auc_b": auc_b,
        })
    return pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_source", nargs="?", default=DATA_URL)
    parser.add_argument("--rscript", default="Rscript")
    args = parser.parse_args()
    cohort, status = read_cohort(args.data_source)
    plan = fold_plan(cohort, status)
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        cohort.to_csv(folder / "cohort.csv")
        plan.to_csv(folder / "fold_plan.csv", index=False)
        subprocess.run([
            args.rscript, str(HERE / "heart_failure_cox_90day.R"),
            str(folder / "cohort.csv"), str(folder / "fold_plan.csv"), temp,
        ], check=True)
        predictions = pd.read_csv(folder / "predictions.csv")
        sort_key = ["seed", "fold", "uci_record"]
        pd.testing.assert_frame_equal(
            plan.sort_values(sort_key, ignore_index=True),
            predictions[plan.columns].sort_values(sort_key, ignore_index=True),
        )
        scores = evaluate(cohort, predictions)
        for filename in ["heart_failure_cox_90day_ph.csv", "heart_failure_cox_90day_interaction.csv"]:
            contents = (folder / filename).read_bytes()
            (HERE / filename).write_bytes(contents)
            print(pd.read_csv(folder / filename).to_string(index=False))
    scores.to_csv(HERE / "heart_failure_cox_90day_cv.csv", index=False, float_format="%.12g")
    print(scores.loc[scores["seed"].eq(42)].to_string(index=False))
    for kind, group in scores.loc[scores["seed"].ne(42)].groupby("specification"):
        delta = group["delta_brier_a_minus_b"]
        print(kind, delta.quantile([0, 0.25, 0.5, 0.75, 1]).to_dict(), f"B better: {delta.gt(0).sum()}/20")


if __name__ == "__main__":
    main()
