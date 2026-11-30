# Reproducibility code for 90-day mortality prediction in heart failure

This repository reproduces an internal comparison of two Cox models for 90-day mortality in the UCI Heart Failure Clinical Records dataset. Model A uses age and left ventricular ejection fraction. Model B adds serum sodium and serum creatinine.

## Data

Download the [UCI Heart Failure Clinical Records dataset](https://doi.org/10.24432/C5Z89R). UCI distributes the data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The input is the original UCI ZIP containing `heart_failure_clinical_records_dataset.csv`. The archived CSV used for this analysis has SHA-256 `9c73cea7468ff5d517801ec050fe9993da5912fce4b56f296f8df3b38dd75912`. Keep the original row order so the seeded folds agree with the paper.

The code archive contains no dataset or patient-level output. Running the analysis creates local outputs, including fold-specific predictions. The repository's ignore file excludes the downloaded ZIP and generated CSV and PNG files.

## Environment

The Cox modeling and evaluation ran with Python 3.12.14, NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1, scikit-learn 1.8.0, scikit-survival 0.27.0, lifelines 0.30.0 and Matplotlib 3.11.2. Use `requirements.txt` to install the pinned Python packages. The original cohort audit and Kaplan–Meier rendering used the same Python version with NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and Matplotlib 3.10.8. The included overview script can also run with the primary pinned environment.

The R analyses ran with R 4.5.0 and survival 3.8-3. Install R 4.5.0, then install and check that package from an R session. Installing an archived source package can require the platform's R build tools.

```r
install.packages(
  "https://cran.r-project.org/src/contrib/Archive/survival/survival_3.8-3.tar.gz",
  repos = NULL, type = "source"
)
packageVersion("survival")
```

Make sure `Rscript` is on your shell path. The last Python script can take `--rscript /path/to/Rscript` if needed.

## Run the analysis

Open a terminal in the repository root. Create and activate the Python environment.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `./.venv/Scripts/Activate.ps1` in place of the `source` line.

Download the publisher's ZIP once and pass it to each script.

```sh
python -c "from urllib.request import urlretrieve; urlretrieve('https://archive.ics.uci.edu/static/public/519/heart+failure+clinical+records.zip', 'uci-heart-failure.zip')"
python heart_failure_cohort_overview.py uci-heart-failure.zip
python heart_failure_cox_first_fold.py uci-heart-failure.zip
python heart_failure_cox_validation.py uci-heart-failure.zip --bootstrap 1000
python heart_failure_step6.py uci-heart-failure.zip
python heart_failure_dca_ipa.py uci-heart-failure.zip
python heart_failure_ipa_dca_bootstrap.py uci-heart-failure.zip
Rscript heart_failure_cox_ph.R uci-heart-failure.zip
python heart_failure_cox_functional_forms.py uci-heart-failure.zip
python heart_failure_cox_90day.py uci-heart-failure.zip
```

The primary validation and the IPA/net-benefit bootstrap each refit both models in 1,000 paired patient resamples and can take several minutes. Run both to reproduce all confidence intervals. The day-90 Python script calls `heart_failure_cox_90day.R` with its fold manifest and a temporary copy of the cohort.

## Scripts and outputs

| Script | Output |
| --- | --- |
| `heart_failure_cohort_overview.py` | 90-day status counts, Kaplan–Meier survival estimate and `heart_failure_kaplan_meier.png` |
| `heart_failure_cox_first_fold.py` | Pilot fold predictions and shared Cox model helpers |
| `heart_failure_cox_validation.py` | Paired five-fold predictions, primary Brier contrast, time-dependent AUC, bootstrap draws and calibration figure |
| `heart_failure_step6.py` | Table 1, calibration points and 20 repeated five-fold comparisons |
| `heart_failure_dca_ipa.py` | 90-day IPA estimates, threshold-specific net benefit and decision-curve figure |
| `heart_failure_ipa_dca_bootstrap.py` | Draws and paired confidence intervals for IPA and net-benefit differences |
| `heart_failure_cox_ph.R` | Full-follow-up Schoenfeld tests |
| `heart_failure_cox_functional_forms.py` | Nine sodium/creatinine functional-form comparisons |
| `heart_failure_cox_90day.py` and `heart_failure_cox_90day.R` | Day-90 administrative-censoring, proportional-hazards and ejection-fraction time-interaction analyses |

The numerical outputs appear in the repository root. As checks on the primary run, look for 299 patients, 69 recorded deaths by day 90, 43 patients censored before day 90 and Brier scores close to 0.16105 and 0.16010 for models A and B.

## License

The analysis code is released under the [MIT License](LICENSE). The source dataset retains UCI's CC BY 4.0 license.
