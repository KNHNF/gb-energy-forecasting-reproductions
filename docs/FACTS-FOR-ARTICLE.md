# Facts for the article

Everything below is taken from files in this repository at commit d323353. Nothing was rerun except the offline smoke test (see RESULT.md). Where the repo does not say, this file says "not in the repo". Numbers are copied from the file named next to them.

Scope note: the repo describes itself as three "reproduction attempts, not replications" (README.md). It is groundwork for an MSc dissertation model, which is a different target (total GB Balancing Mechanism cost) and is not in this repo.

## Cross-cutting facts

* Data layer: `gb-bm-data` (separate repo, link in README.md). Sources named: Elexon BMRS API and Carbon Intensity API. Versions of the APIs used: not in the repo.
* No published code exists for any of the three papers, according to the root README.md. Lucas README says it checked this on 2026-08-14. The other two READMEs do not give a check date.
* Data alignment issue (README.md, section "A data alignment note"): `gb-bm-data` 0.1.0 numbered demand and generation-mix settlement periods from 00:00 UTC, which the README says is two periods behind official numbering in British Summer Time, so those features are misaligned with the price target by an hour for about seven months a year. The README says the reproductions were not rerun after the fix and that the effect on these models is unchecked. The README also quotes a 0.014% day-ahead error change from the dissertation model; that number is not backed by any file in this repo.
* Random seeds, hardware, library versions, run times: not in the repo (the READMEs give rough fetch times only, e.g. "~20-40 min").
* Saved model weights: not in the repo. Processed feature files are not committed (`.gitignore`, and Lucas README says so). Raw data is committed only for the Lucas paper-window run (`lucas-2020-reproduction/data/raw_paper_window/`). The Bunn and main-run Lucas raw data are not in the repo, so those results cannot be rerun from the repo alone.
* Tests: one file, `tests/test_smoke.py`, two tests. It checks that the saved result JSONs contain the metrics the figure uses, and that `make_summary_figure.py` regenerates the PNG. It does not fetch data, train a model, or check any metric against a paper. CI runs it (`.github/workflows/tests.yml`).
* Summary figure: `docs/reported_vs_reproduced.png`, drawn from the saved JSONs by `make_summary_figure.py`. It shows three panels only: Lucas XGBoost MAE, Deng one-step RMSE, Bunn out-of-sample RMSE for regime switching.

## Paper 1: Lucas et al. (2020)

**Reference (README.md, lucas-2020-reproduction/README.md):** Lucas, A., Pegios, K., Kotsakis, E. and Clarke, D. (2020) 'Price Forecasting for the Balancing Energy Market Using Machine-Learning Regression', *Energies*, 13(20), p. 5420. https://doi.org/10.3390/en13205420

**What was reproduced:** the paper's feature categories and model comparison (Gradient Boosting, Random Forest, XGBoost), with XGBoost as the paper's best model. An LSTM was added by the repo author; it is not one of the paper's models, so there is no paper number for it.

**Target:** System Buy Price (GBP per MWh) per settlement period, used as the GB balancing price. The README gives the reason (single cash-out price since the P305 reform, so SBP and SSP are effectively the same series).

**Data used (lucas-2020-reproduction/README.md):**

| | Main run | Paper-parity run |
|---|---|---|
| Fetch range | 2023-07-01 to 2025-06-30 | 2018-01-01 to 2019-07-31 |
| Final feature rows | 32,706 | 19,853 |
| Rows dropped for missing generation mix | 2,311 of 35,065 (6.6%) | 7,626 of 27,527 (27.7%) |
| Actual feature table start | not stated for the main run | 2018-05-10 |

The paper's own date range is "not confirmed against the original PDF" (README). The paper-parity run is a comparable-length window, not a dated match. Split: chronological 80/20, no shuffling; main run 26,164 train rows and 6,542 test rows. The test-set size for the paper-parity run is not in the repo.

**Paper versus repo, XGBoost (files: `lucas-2020-reproduction/results/paper_comparison.json` and `paper_comparison_paper_window.json`):**

| Metric | Paper | Repo, main run 2023 to 2025 | Repo, paper-parity run 2018 to 2019 |
|---|---|---|---|
| MAE | 7.89 | 11.85 | 7.88 |
| MSE | 124.74 | 305.62 | 161.86 |
| R2 (%) | 76.8 | 84.6 | 65.9 |

**All models (files: `results/model_comparison.csv`, `results/model_comparison_paper_window.csv`):**

| Model | Main MAE | Main MSE | Main R2 % | Parity MAE | Parity MSE | Parity R2 % |
|---|---|---|---|---|---|---|
| GradientBoosting | 10.78 | 251.11 | 87.3 | 7.78 | 151.95 | 68.0 |
| RandomForest | 10.74 | 261.61 | 86.8 | 8.66 | 170.89 | 64.0 |
| XGBoost | 11.85 | 305.62 | 84.6 | 7.88 | 161.86 | 65.9 |
| LSTM | 20.87 | 775.17 | 60.9 | 11.35 | 296.89 | 37.5 |

**Where results differed and the reason the repo gives:**

1. XGBoost MAE on the paper-parity run (7.88) is within 0.01 of the paper (7.89). The README calls this a coincidence on typical error size, not a validated match, because R2 and MSE both diverge and XGBoost was not the best model in that run. Only this one number across the whole repo matches its paper closely.
2. Gradient Boosting beat XGBoost on both runs, the opposite of the paper's ranking. The repo says all models used library defaults plus `n_estimators=300` for RF and XGBoost, with no tuning.
3. R2 is lower on the paper-parity run. The README attributes this to calmer prices in 2018 to 2019 (mean 51.68, max 375.00 GBP/MWh) versus 2023 to 2025 (mean 75.66, max 669.21). That is the README's explanation; no analysis file in the repo tests it.
4. LOLP and de-rated margins are missing. The paper ranks aggregated LOLP at 27.5% importance and de-rated margins at 8.9% (README). The repo cannot get either from BMRS historically. In the repo's main-run XGBoost, `netImbalanceVolume` has 33.7% importance and `balancing_price_lag1` 32.1%, with `base_production_mw` at 9.0% (README; full table in `results/feature_importance.csv`).
5. The LSTM is far worse than the tree models. The README says no effort was made to tune it (20 epochs, single layer, 48-period lookback).

**Feature differences from the paper (README table):** LOLP replaced by NIV and its lags (proxy); base production derived from generation-mix percentages (proxy); day-ahead price replaced by the price from 48 periods earlier (proxy); de-rated margins not reproduced. The repo also adds `balancing_price_lag1`, `balancing_price_lag2` and `day_ahead_price_proxy`, which are not in the paper and which the README says are the two dominant features. This means the repo's model has access to lagged prices of the target, which is a material difference from the paper's feature set.

**Repo's own stated limitations:** paper date range unconfirmed; paper currency symbol corrupted in the PDF text extraction, so GBP/MWh is "almost certainly" the unit but unconfirmed; LOLP and de-rated margins absent; Carbon Intensity gaps (rows dropped, not imputed); data alignment issue above.

## Paper 2: Bunn et al. (2021) and Ganesh and Bunn (2024)

**References.** The repo gives two versions of the author lists. They do not agree, so check against the real papers before quoting.

* Root README.md and its References section: Bunn, D.W., Inekwe, J.N. and MacGeehan, D. (2021) 'Analysis of the Fundamental Predictability of Prices in the British Balancing Market', *IEEE Transactions on Power Systems*, 36(2), pp. 1309-1316. https://doi.org/10.1109/tpwrs.2020.3015871 and Ganesh, V.N. and Bunn, D. (2024) 'Forecasting Imbalance Price Densities With Statistical Methods and Neural Networks', *IEEE Transactions on Energy Markets, Policy and Regulation*, 2(1), pp. 30-39. https://ieeexplore.ieee.org/document/10177230/
* `bunn-ganesh-2021-2024-reproduction/README.md` header: Bunn, D., Andresen, A., Chen, D. and Westgaard, S. (2021), same title, journal only; and Ganesh, S. and Bunn, D. (2024), journal given as "IEEE ...".

The root README says commit 46c30b0 "Fix citation errors, add References section with verified links", so the root version is the later and probably the corrected one. The subfolder README was not updated to match.

**What was reproduced:**

* Part 1 (Bunn 2021): a 2-regime Markov-switching autoregression (statsmodels `MarkovAutoregression`, order 2, transition probabilities driven by `niv_lag2`) against a linear AR(2) plus NIV benchmark. Script `src/03_bunn_regime_switching.py`.
* Part 2 (Ganesh and Bunn 2024): a fully connected neural network for point forecasts (two hidden layers, 128 and 8 units) and the same network with pinball loss for quantiles 0.01, 0.05, 0.50, 0.95, 0.99. Script `src/04_ganesh_bunn_fcnn.py`. The README says the 128/8 architecture was "recalled from the source PDF at moderate confidence, not re-verified a second time".

**Data used:** BMRS, 2016-07-01 to 2019-09-30; 56,970 raw rows, 56,513 after cleaning and lag construction. The README says the papers' estimation window is 1 July 2016 to 30 June 2019, extended to 30 September 2019 for the neural network hold-out. Generation mix covers only 23,376 of 56,970 rows (about 41%) but is not used by the reproducible regressors. Out-of-sample split: chronological 80/20, which is not the papers' own backtest design.

**Regressors reproduced:** price lags 1 and 2, NIV lag 2, and a sparse `nonbm_stor_lag2` (23 events in the window). Not reproduced: de-rated margin, wind/solar/demand forecast errors, Inter Delta, LOLP dummy. The README says 2 of 7 to 8 explanatory variables are directly reproducible.

**Paper versus repo, Part 1 RMSE (file: `bunn-ganesh-2021-2024-reproduction/results/bunn_2021_comparison.json`):**

| | Paper RS | Paper linear | Repo RS | Repo linear |
|---|---|---|---|---|
| In-sample RMSE | 19.29 | 18.98 | 27.43 | 25.78 |
| Out-of-sample RMSE | 14.7 | 15.4 | 16.47 | 15.37 |

The paper's other backtests (train 2017 to 2019 and forecast 2016: RS 22.1, linear 24.5; Nov to Dec 2016 rolling: RS 20.8, linear 23.0, GARCH 23.4) were not reproduced (same JSON, `note`).

**Paper versus repo, Part 2 point forecast (file: `results/ganesh_bunn_2024_comparison.json`):**

| Metric | Paper FCNN | Repo |
|---|---|---|
| RMSE | 14.5 | 15.28 |
| MAE | 11.4 | 10.13 |
| R2 | 0.66 | 0.47 |

Density forecast, repo only (no paper numbers were extracted): empirical coverage of the 5th to 95th interval 0.906 against 0.90 nominal; 1st to 99th interval 0.983 against 0.98 nominal. Pinball loss by quantile: 0.01: 0.432, 0.05: 1.412, 0.5: 4.464, 0.95: 1.779, 0.99: 0.601. The same JSON says paper pinball-loss numbers were "not confidently recalled", so nothing can be compared.

**Where results differed and the reason the repo gives:**

1. The regime-switching model is worse than the linear model in the repo on both RMSE measures, the opposite of the paper. The README says the fitted regimes differ only by variance (sigma2 0.33 versus 929, near-unit-root AR(1) in both), so the model found volatility clustering rather than distinct dynamics, "most plausibly" because five of seven explanatory variables are missing. This is the README's inference. No file tests it.
2. In-sample RMSE is about 8 to 9 higher than the paper's for both models (27.43 and 25.78 versus 19.29 and 18.98). The repo gives no separate reason beyond the missing regressors.
3. FCNN RMSE (15.28) is close to the paper's (14.5), MAE is better than the paper's, R2 is well below. The README's explanation (missing fundamentals hurt R2 more than typical error) is an unverified inference. Note the repo's FCNN beats its own regime-switching model, which the README links to the paper's narrative that neural nets add value.
4. Adding `nonbm_stor_lag2` changed nothing to two decimal places in Part 1, and moved Part 2 only marginally (RMSE 15.12 to 15.28, MAE 10.16 to 10.13, R2 0.48 to 0.47). The pre-NONBM result files are not in the repo, so those earlier numbers come from the README text only.

**Disclosed deviation:** price was winsorised at the 0.1 and 99.9 percentiles (train split only) before fitting the switching model, because the unclipped series (max 1528.72, 29 points above 500) made the likelihood underflow and the fit degenerate. RMSE is computed against unclipped prices. The paper is said not to report clipping.

**Repo's own stated limitations:** most explanatory variables missing; thin generation-mix coverage; only one chronological split rather than the papers' backtests; architecture recalled from the PDF at moderate confidence; no paper density numbers.

**Not in the repo:** `bunn_train_log.txt`, which the README cites for full parameter estimates, is git-ignored and not committed (`.gitignore` line 8). The regime parameters quoted in the README (sigma2 0.33 and 929, constants 15.80 and 15.79) therefore cannot be checked from the repo.

## Paper 3: Deng et al. (2023)

**Reference.** The repo gives two versions.

* Root README.md and References: Deng, S., Inekwe, J.N., Smirnov, V., Wait, A. and Wang, C. (2023) 'Machine Learning and Deep Learning Forecasts of Electricity Imbalance Prices'. SSRN. https://ssrn.com/abstract=4475210
* `deng-2023-reproduction/README.md` header: Deng, Z., et al. (2023), same title, SSRN.

The initial in the subfolder ("Z.") disagrees with the root ("S."). Check before quoting.

**What was reproduced:** the paper's headline claim that a seasonal-attention BiLSTM beats a plain BiLSTM on extreme price events (paper range 25 to 37% improvement, per README). Univariate input of 48 lags of price; a learnable elementwise gate `f_A` (48 weights initialised 1 to 48) applied before the BiLSTM; batch size 2048, 20 epochs, learning rate 0.00001, Adam, MSE loss on min-max scaled prices. One-step-ahead only. BiLSTM hidden size 64 is not from the paper ("not stated in the source text"). Script `src/02_bilstm_model.py`.

The README says this is the second version. The first, multivariate attempt guessed at inputs, mechanism, dates and schedule and gave a -3.6% result on extreme events; the numbers for that first attempt are quoted in the README but its result files are not in the repo.

**Data used:** the raw system price file from the Bunn reproduction (BMRS, 2016-07-01 to 2019-09-30), only `systemBuyPrice`. The README gives the paper's window as 1 July 2016 to 30 June 2019 (52,560 half-hourly points). The test set is the final 2,000 points (`N_TEST = 2000` in the script). Note the repo's data runs to 30 September 2019, so the "final 2,000 points" are the end of September 2019, which is after the paper's window; the README calls the data a superset of the paper's window but does not say that the test set therefore falls outside the paper's period. That is an observation from reading the two facts together, not a statement in the repo.

**Paper versus repo (files: `deng-2023-reproduction/results/model_comparison.json` and `.csv`):**

| Model | MAE | RMSE | R2 % |
|---|---|---|---|
| BiLSTM baseline (repo) | 21.04 | 25.75 | -48.7 |
| Seasonal-Attention BiLSTM (repo) | 23.19 | 27.91 | -74.7 |
| Paper SA-BiLSTM, one step, full sample | not in the repo | 13.035 | not in the repo |

Extreme-event comparison (bottom and top 5% of the 2,000 test points, n = 218 in both models):

| Model | MAE extreme | MAE normal |
|---|---|---|
| BiLSTM baseline | 37.38 | 19.04 |
| Seasonal-Attention BiLSTM | 28.13 | 22.59 |

Improvement of attention over baseline on extreme events: 24.7%, against the paper's reported 25 to 37% (JSON).

**Where results differed and the reason the repo gives:**

1. Both models have negative R2 (worse than predicting the mean over the test window), and RMSE is about double the paper's 13.035. The README attributes this to the paper's stated learning rate and epochs under-converging on a series with extreme spikes up to 1528.72 GBP/MWh, and says no fix was added so as not to depart from Algorithm 1. That explanation is not tested by any file in the repo.
2. The extreme-event gain is 24.7%, just below the paper's range. Reading the table above, the attention model is worse than the baseline on MAE overall (23.19 versus 21.04), on RMSE, on R2, and on normal events (22.59 versus 19.04). It is better only on the extreme-event subset. The README states the extreme-event and overall results but its prose describes the 24.7% as "a genuinely close match"; the paper range starts at 25, so it is outside the range.
3. The 218 extreme points are more than 10% of 2,000 (200). The script uses quantile thresholds on the test targets with inclusive comparisons; the reason for 218 rather than about 200 is not in the repo. Not checked.

**Repo's own stated limitations:** hidden size not from the paper; seeds and initialisation not recoverable; only one-step horizon (the paper also reports k = 2, 3, 4); overall accuracy does not match; "still not a replication".

## What can honestly be claimed in a CV bullet

1. Rebuilt the methods of three published GB imbalance price forecasting papers from the paper text, with no author code available, using Elexon BMRS and Carbon Intensity data. Evidence: `README.md`, the three subfolder `src/` directories.
2. Reported the gaps against the published figures openly in each README, including results worse than the papers (negative R2 for the Deng models, regime switching losing to linear in the Bunn work), rather than tuning to match. Evidence: `deng-2023-reproduction/results/model_comparison.json`, `bunn-ganesh-2021-2024-reproduction/results/bunn_2021_comparison.json`, `lucas-2020-reproduction/results/paper_comparison_paper_window.json`.
3. Added a smoke test and CI that validate the saved results and regenerate the comparison figure from them. Evidence: `tests/test_smoke.py`, `.github/workflows/tests.yml`, `make_summary_figure.py`. The test checks file structure and figure generation only, not model accuracy.

## What must not be claimed

* That any paper was replicated or reproduced to its published accuracy. The repo says "reproduction attempts, not replications". One metric (Lucas XGBoost MAE 7.88 versus 7.89, paper-parity window) matches closely, and the README itself calls it a coincidence.
* That results are "validated" or "verified" against the papers. The paper numbers in the repo came from PDF text extraction (Lucas, with the currency symbol unconfirmed) or from reading PDFs (Deng, re-read on 2026-09-12). The Bunn and Ganesh architecture was recalled from the PDF at moderate confidence and the paper density numbers were not extracted. The PDFs themselves are not in the repo, so none of the paper figures can be checked from it.
* That the Deng seasonal-attention model works. In the repo it is worse overall than the plain BiLSTM and has negative R2; only the extreme-event subset favours it, and 24.7% is below the paper's 25 to 37% range.
* That the Bunn regime-switching model beat the linear model. It did not.
* That the Lucas XGBoost reproduction has the paper's feature set. LOLP and de-rated margins are absent, three features are proxies, and lagged target prices are added.
* That the three reproductions have been rerun since the settlement period alignment fix. The README says they have not.
* That the tests prove model accuracy. They do not.
* That the Bunn and Deng runs are reproducible from this repo alone. Their raw data and the Bunn training log are not committed, and the Deng run depends on the Bunn raw data folder.
* Anything about the dissertation model's performance. It is not in this repo.
