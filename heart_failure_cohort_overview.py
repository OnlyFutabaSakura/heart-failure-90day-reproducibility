"""Reproduce the 90-day outcome audit and Kaplan–Meier cohort figure."""

from pathlib import Path
import sys

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import CensoredData, ecdf


DATA_URL = "https://archive.ics.uci.edu/static/public/519/heart+failure+clinical+records.zip"
HORIZON = 90
HERE = Path(__file__).resolve().parent


def plot_survival(days, died):
    observations = CensoredData.right_censored(days, censored=~died)
    survival = ecdf(observations).sf
    confidence = survival.confidence_interval(confidence_level=0.95, method="log-log")
    estimate = float(survival.evaluate(HORIZON))
    lower = float(confidence.low.evaluate(HORIZON))
    upper = float(confidence.high.evaluate(HORIZON))

    times = np.r_[0, survival.quantiles]
    values = np.r_[1, survival.probabilities]
    curve_lower = np.r_[1, confidence.low.probabilities]
    curve_upper = np.r_[1, confidence.high.probabilities]
    censored_days = np.sort(days[~died].unique())

    figure = Figure(figsize=(8.8, 5.25), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    blue, accent = "#155677", "#a54423"
    ax.fill_between(
        times, curve_lower, curve_upper, step="post", color=blue, alpha=0.15,
        label="95% confidence interval",
    )
    ax.step(times, values, where="post", color=blue, linewidth=2.3, label="Kaplan–Meier estimate")
    ax.plot(
        censored_days, survival.evaluate(censored_days), "|", color=blue, alpha=0.60,
        markersize=6, label="Censoring time",
    )
    ax.vlines(HORIZON, 0, estimate, color=accent, linestyle="--", linewidth=1.2, alpha=0.8)
    ax.scatter(HORIZON, estimate, s=45, color=accent, edgecolor="white", linewidth=0.8, zorder=5)
    ax.annotate(
        f"Day {HORIZON}: {estimate:.1%} survival", xy=(HORIZON, estimate), xytext=(103, 0.89),
        color=accent, fontsize=11, fontweight="medium",
        arrowprops={"arrowstyle": "-", "color": accent, "linewidth": 1.0},
    )
    ax.set(
        xlim=(0, 290), ylim=(0, 1.055), xlabel="Days from recorded start of follow-up",
        ylabel="Estimated survival",
    )
    ax.set_xticks(np.arange(0, 271, 30))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title(
        "Kaplan–Meier survival in the heart failure cohort\n"
        f"UCI Heart Failure Clinical Records · {len(days)} patients",
        loc="left", fontsize=15, pad=12,
    )
    ax.grid(axis="y", color="#e5ebef", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#a4aeb6")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    figure.savefig(HERE / "heart_failure_kaplan_meier.png", dpi=200, facecolor="white")
    return estimate, lower, upper


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else DATA_URL
    patients = pd.read_csv(source, compression="zip")
    days = patients["time"]
    died = patients["DEATH_EVENT"].eq(1)
    death_by_day_90 = died & days.le(HORIZON)
    audit = pd.Series({
        "Death by day 90": death_by_day_90.sum(),
        "No death recorded through day 90": (days.ge(HORIZON) & ~death_by_day_90).sum(),
        "Censored before day 90": (~died & days.lt(HORIZON)).sum(),
    })
    assert audit.sum() == len(patients)
    print(audit.to_string())
    print(f"Total patients: {len(patients)}")
    estimate, lower, upper = plot_survival(days, died)
    print(f"Day-{HORIZON} survival: {estimate:.6%} (95% CI {lower:.6%} to {upper:.6%})")


if __name__ == "__main__":
    main()
