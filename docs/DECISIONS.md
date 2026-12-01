# Design Decisions Log

Each entry records what was decided and why. Entries are numbered D1-D25 and referenced by number in the README and code comments.

## D1. Problem framing and target
- **Decision:** Binary classification on Lending Club loans issued 2007–2018 (2,260,701 raw rows). Only loans with a final outcome are kept: `Fully Paid` (1,076,751) and "Does not meet the credit policy. Status:Fully Paid" (1,988) → repaid; `Charged Off` (268,559), "Does not meet the credit policy. Status:Charged Off" (761) and `Default` (40) → defaulted. Dropped: `Current`, `Late (31-120 days)`, `In Grace Period`, `Late (16-30 days)` (912,569 total, outcome unknown) and 33 footer rows with no `loan_status`. Result: 1,348,099 completed loans with a 19.98% default rate (before the individual-applications filter in D19).
- **Why:** Loans that are still open have no known outcome. Labeling them would add label noise and bias the model toward "repaid". The footer rows aren't loans.

## D2. Positive class and reported output
- **Decision:** The model predicts `default = 1`. The app reports P(repaid) = 1 − P(default).
- **Why:** Default is the minority class (~20%) and the costly event. Precision, recall and F1 mean the most when measured on it. The user-facing question is "will this loan be repaid?", so the app reports the complement.

## D3. Feature allowlist (leakage prevention)
- **Decision:** Only features known on the application date are used, listed explicitly in `configs/config.yaml`. Any column not on the list is excluded by default.
- **Why:** The dataset is a snapshot taken after loans finished, so many columns are consequences of the outcome (`total_pymnt`, `recoveries`, `last_pymnt_d`, `last_fico_*`, `out_prncp`, `hardship_*`, `settlement_*`). Including any of them would make the model look far better than it could be on new applicants (this project did not train such a model; the columns are excluded by design). With ~150 columns, a blocklist risks missing one; an allowlist fails safe.
- **Expected effect:** A realistic ROC-AUC of about 0.68–0.72. A much higher score would suggest leakage.
- **Final allowlist:** required: `loan_amnt`, `term_months`, `annual_inc`, `fico_score`, `dti`, `purpose`; optional: `emp_length_years`, `home_ownership`, `revol_util`, `open_acc`, `delinq_2yrs`, `inq_last_6mths`, `pub_rec`, `credit_history_years`. Also excluded: `installment` (derived from `int_rate`), `funded_amnt_inv`, `initial_list_status` and `verification_status` (set after the application), free-text fields (`emp_title`, `desc`, `title`), and detailed credit-bureau fields (e.g. `mo_sin_*`, `num_*`, `bc_*`) that applicants can't supply in a chat.

## D4. Lending Club's own risk outputs are excluded
- **Decision:** `grade` and `sub_grade` are excluded. `int_rate` is excluded from the main feature set and tested in a separate experiment.
- **Why:** These are outputs of Lending Club's own credit model. Using them would piggyback on that model rather than learning from borrower information, and a real applicant wouldn't know their sub-grade. The `int_rate` experiment measures how much it adds.

## D5. Issue date
- **Decision:** `issue_d` is never a model feature. It is used only for EDA (default rate by year) and an out-of-time robustness check: train on 36-month loans issued 2012–2014, test on 2015.
- **Why:** A date isn't a borrower attribute, and future applications fall outside the training date range. The out-of-time test isn't the primary split because of maturity bias: loans issued in 2016–2018 that had already finished are skewed toward early payoffs and early defaults.

## D6. Data split
- **Decision:** Duplicate loan `id`s are removed. The **full** clean dataset is split into stratified 60/20/20 train/validation/test sets with a fixed seed, and **then** each split is downsampled (D9). All EDA uses the training split only, and the learning curve trains on training data and scores on validation. All imputers, encoders and scalers are fit on train only, inside an sklearn `Pipeline` saved with the model. An overlap check fails loudly if any loan id appears in two splits.
- **Why:** Fitting any transform on val or test data leaks their statistics into training. Saving the pipeline means inference uses exactly the transforms learned from train.

## D7. Model selection protocol
- **Decision:** Hyperparameters, decision threshold, calibration and model choice are decided using validation metrics only (primary: `val_roc_auc`, with the tie rule in D22). Test metrics are logged for every run for reporting, but never used to make a decision.
- **Why:** If the test set influences choices, it is no longer an unbiased estimate of performance.
- **Early stopping:** XGBoost runs with early stopping watch the validation split (validation is the tuning set). The test split is never used during training or selection.

## D8. Class imbalance
- **Decision:** Class weighting (`class_weight="balanced"`; XGBoost `scale_pos_weight` = negatives/positives computed on train) is tested as an experiment variable, alongside stratified splits, imbalance-aware metrics (ROC-AUC, PR-AUC, precision/recall/F1 on the default class), a decision threshold tuned on validation, and calibration checks (Brier score, log loss). No SMOTE or other resampling.
- **Why:** There are ~263k real defaults (19.89% of 1,322,293), so synthetic samples add little. SMOTE handles mixed categorical data poorly, distorts probabilities, and is a common source of leakage. Class weighting has a similar effect to oversampling without growing the dataset. Weighting can inflate predicted probabilities, so calibration is checked, and a sigmoid calibrator fit on validation data is added if needed.
- **Result:** Class weighting was tested head-to-head (`xgb_deep_weighted_es` vs. `xgb_deep_unweighted_es`). It gave no ranking benefit (val ROC-AUC 0.6968 vs. 0.6967) but badly inflated probabilities (val Brier 0.2158 vs. 0.1462). The final model is therefore unweighted. Imbalance is handled by threshold tuning on validation and imbalance-aware metrics, and calibration is checked on the final model (sigmoid calibration on validation only if needed).
- **Final model calibration:** The selected unweighted model had validation ECE 0.0037 (limit 0.02), so no calibrator was added. Test ECE 0.0043.

## D9. Compute and memory
- **Decision:** The CSV is read in chunks, keeping only the allowlisted columns, with `float32` and `category` dtypes. It is filtered to completed loans and cached as Parquet in `data/processed/`. After the 60/20/20 split of the full dataset (D6), each split is downsampled with stratification so the total is `sample_size` (config, 300k: 180k train / 60k validation / 60k test).
- **Why:** The raw file has ~2.26M rows × ~150 columns. Loading it whole would use several GB of RAM, and parsing the CSV takes over a minute per load. Every run uses the same sample so comparisons are fair. All experiment hyperparameters (including XGBoost's early-stopping metric, `eval_metric: auc`) come from `configs/config.yaml`. Sampling within each split (rather than before splitting) guarantees the sampled test rows come only from the held-out test split.
- **Learning curve (training split → validation):** ROC-AUC 0.6672 (10k rows), 0.6904 (50k), 0.6972 (100k), **0.6988 (180k, chosen)**, 0.7010 (400k), 0.7023 (793k, all). The chosen size gives up 0.0035 AUC for ~4.4x less training data per run, a good trade across 10 experiments. Figure: `reports/figures/06_learning_curve.png`.

## D10. Experiment grid
- **Decision:** 10 MLflow runs: logistic regression ×2, random forest ×2, XGBoost ×3 (including weighted vs. unweighted), the deep weighted XGBoost configuration + `int_rate`, the same configuration with core features only, and an MLP neural network.
- **Why:** The grid covers three algorithm families plus a neural network, regularization strength, the effect of class weighting, and two feature-set comparisons. The configurations differ in meaningful ways, not just random seeds.

## D11. Neural network implementation
- **Decision:** sklearn `MLPClassifier` instead of Keras.
- **Why:** It is a real feedforward network without TensorFlow's ~500 MB footprint in the environment and Docker image. Limitation: it doesn't support class weights, so it relies on threshold tuning alone. That is itself a useful comparison.

## D12. User input design
- **Decision:** Required inputs: loan amount, term, annual income, credit score, monthly debt payments (excluding mortgage) or DTI, and purpose. All other features are optional and imputed with training-set statistics; the app tells the user which values were assumed. If a required input is missing, the app asks a follow-up question instead of predicting.
- **Why:** Users need to be able to describe their situation in a sentence or two. The core-features experiment (D10) measures how much accuracy that simplicity costs.
- **No missing-value indicators:** In Lending Club data, a blank field (e.g. employment length) can itself signal risk. In the app, a missing value usually means the user didn't mention it. Learning from missingness would penalize users for what they left out of a chat message, so missing values are only median-imputed.

## D13. LLM provider and secrets
- **Decision:** Nebius Token Factory (formerly Nebius AI Studio) through its OpenAI-compatible API. The key, base URL and model name are read from environment variables loaded from `.env` with `python-dotenv`. `.env` is excluded by `.gitignore` and `.dockerignore`; `.env.example` (placeholders only) is committed. If the key is missing or still the placeholder, the app stops with a clear error. The key is never printed, logged, displayed, or logged to MLflow. In Docker, it is passed at run time with `--env-file`, never baked into the image.
- **Why:** It is the course provider, and keeping secrets out of the source code is a project requirement. Failing fast on a missing key gives a clear error instead of a confusing 401 later.

## D14. Dependencies
- **Decision:** Runtime dependencies are pinned in `requirements.txt`; dev-only tools (DVC, Kaggle CLI, Jupyter, seaborn) are in `requirements-dev.txt`. The file is written by hand, not with `pip freeze`. Python 3.12 is used locally and in Docker (3.14 is too new for the pinned packages to have prebuilt wheels).
- **Why:** On Windows, `pip freeze` captures Windows-only packages that break a Linux Docker build, and keeping dev tools out keeps the image small. Matching Python versions locally and in Docker avoids "builds on my machine only" problems. Transitive dependencies that broke or warned with newer releases are also pinned: sqlalchemy==2.0.36 (MLflow 2.19 imports a name removed in SQLAlchemy 2.1) and scipy==1.14.1 (newer SciPy warns about a solver option scikit-learn 1.5 still passes). In `requirements-dev.txt`, `pathspec==0.12.1` is pinned because DVC 3.58 imports a private name that newer `pathspec` releases removed. This is a reminder that `pip check` only verifies declared version ranges, so pinning direct dependencies isn't enough on its own. On Linux, XGBoost is installed as `xgboost-cpu` (D25).

## D15. Data versioning
- **Decision:** The raw file is tracked with DVC: the pointer file is committed to Git and the data is pushed to a local DVC remote. Processed data is regenerated by `python -m src.preprocess`; the exported model is tracked with DVC (D18).
- **Why:** Data and model files are kept out of Git, as required. Reviewers can't access the local remote, so the README gives Kaggle download steps.

## D16. Testing strategy
- **Decision:** Tests use a small synthetic fixture dataset, and the LLM client is mocked in the interface tests.
- **Why:** `pytest tests/ -v` should pass in seconds on any machine, without the 393 MB dataset (1.6 GB uncompressed) or an API key.
- **Result:** 42 test cases from 38 test functions (13 preprocessing, 8 model, 17 interface; 3 interface tests are parametrized, giving 21 interface cases). On the development machine all 42 pass. On a fresh clone without the exported model and processed data, the 3 real-model tests (output range, sensible directions, test-split ROC-AUC ≥ 0.68) are skipped and the other 39 pass, because everything else uses synthetic data and a fake LLM. `pytest tests/ -v` needs no dataset, model, or API key.

## D17. LLM model choice
- **Decision:** The LLM is `nvidia/Nemotron-3_5-Lightning` on Nebius Token Factory Serverless (Nebius's recommended replacement for the retired Llama 3.3 70B), set only via the `LLM_MODEL` environment variable. Selection criteria: reliable function calling/JSON output, non-reasoning (or reasoning that can be disabled) for low latency and parseable output, and low cost. The app checks at startup that the configured model is available. Extraction runs at `temperature=0`.
- **Why:** The LLM only extracts features and explains results; the trained model produces the prediction, so a large frontier model isn't needed. Providers retire models: `meta-llama/Llama-3.3-70B-Instruct`, the model in the course-era examples, was removed from Nebius Serverless on Aug 31, 2026. Keeping the ID in config, plus a startup check, turns a future retirement into a one-line fix instead of a silent failure.
- **Reasoning mode:** Nemotron 3.5 Lightning reasons by default, writing a "thinking process" before its answer. That uses up tokens and would break JSON parsing. Every call passes `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`, which was tested on Nebius Serverless and returns a direct answer. As a backup, the parser removes any reasoning text before reading the JSON, and an interface test covers that case.

## D18. Distributing the trained model
- **Decision:** The exported model (`models/credit_risk_model.joblib`) is tracked with DVC: its `.dvc` pointer is committed to Git and the file is pushed to the DVC remote. `models/model_metadata.json` (features, threshold, input ranges, imputation defaults, metrics; no data) is committed to Git. The full model can be rebuilt from the Kaggle data with four commands: `python -m src.preprocess`, `python -m src.train`, `python -m src.compare_runs`, `python -m src.finalize` (about 5-10 minutes after download; the 10 training runs take ~2 minutes). The Docker image is built from the local model file.
- **Why:** Model artifacts must stay out of Git. The metadata file is small and documents exactly what the app loads. Rebuilding is fast, so reviewers can reproduce the model without access to the local DVC remote.

## D19. Individual applications only
- **Decision:** Keep only rows where `application_type == "Individual"`.
- **Why:** Joint applications depend on co-borrower fields (`dti_joint`, `annual_inc_joint`, `sec_app_*`) that the single-borrower chat interface doesn't collect. Mixing both types would leave those fields missing for most rows.
- **Effect:** Removed 25,806 joint applications (1.9% of completed loans). Final clean dataset: 1,322,293 loans, 19.89% default rate, issued Jun 2007 – Dec 2018. No duplicate IDs. Missing values: `emp_length_years` 5.7%, `revol_util` 0.06%, all others under 0.01% (see `reports/data_summary.json`).

## D20. Geographic features excluded (fairness)
- **Decision:** `addr_state` and `zip_code` are not used, even though they're known at application time.
- **Why:** Location can act as a proxy for protected characteristics. Using it in a credit model raises fair-lending concerns (redlining) under laws like the Equal Credit Opportunity Act. We accept a possible small loss of AUC in exchange for a model that would be defensible in a real lending setting.

## D21. Outliers kept
- **Decision:** No clipping or removal of extreme but plausible values (e.g. `revol_util` up to 892%, `pub_rec` up to 54, `annual_inc` up to $11M). `annual_inc` is log-transformed (`features.log_transform` in `configs/config.yaml`). Only impossible values (negative or >100% DTI, zero income) are set to missing.
- **Why:** These are rare, plausible values (utilization can exceed 100% when a credit limit is cut). Tree models are unaffected by outliers, and standardization limits their effect on logistic regression and the MLP. The app validates user inputs against training ranges, so these extremes can't come from users.

## D22. Model selection rule
- **Decision:** (1) Only runs using the `full` or `core` feature sets are eligible (the `int_rate` run is a measurement, not a candidate, D4). (2) Rank by validation ROC-AUC. (3) Runs within 0.002 AUC of the best eligible run are treated as tied (smaller than the standard error of a single AUC estimate at this size: ~0.003 by the Hanley-McNeil formula with 11,934 defaults and 48,066 repaid loans in validation). (4) Ties are broken by the lowest validation Brier score, because the app reports a probability.
- **Result:** `xgb_deep_unweighted_es` (val ROC-AUC 0.6967, Brier 0.1462) over `xgb_deep_weighted_es` (0.6968, 0.2158) and `xgb_shallow_weighted` (0.6962, 0.2181).
- **Findings:** XGBoost > MLP > random forest > logistic regression; `int_rate` adds +0.015 AUC (Lending Club's pricing carries its own model's signal); the core 6 features alone cost −0.013 AUC.

## D23. Final model results
- **Model:** `xgb_deep_unweighted_es` (XGBoost, depth 6, learning rate 0.05, early stopping on validation, no class weighting), full feature set. Selected by `src/compare_runs.py` using the D22 rule.
- **Test split (scored once):** ROC-AUC 0.6954, PR-AUC 0.3565 (base rate 0.199), F1 0.4138 (precision 0.311, recall 0.619) at decision threshold 0.2044 (tuned on validation), Brier 0.1466 (vs. 0.1593 for always predicting the base rate), ECE 0.0043.
- **Out-of-time check (D5):** trained on 36-month loans issued 2012–2014, ROC-AUC 0.6608 on an in-time holdout vs. 0.6600 on 2015 loans (drop 0.0008) while the default rate rose from 13.3% to 14.8%. Ranking quality is stable over time.
- **Interpretation:** The model ranks applicants meaningfully better than chance using only application-time information, and its probabilities are well calibrated, so the app can report them directly as P(repaid) = 1 − P(default). It is a risk estimate, not a lending decision.

## D24. LLM interface design
- **Decision:** All logic is in `src/assistant.py`; `src/app.py` is only the Streamlit UI. Each message goes through: (1) **extraction** with forced tool calling (schema restricted to the model's own categories; the previous assistant question is included for context; JSON-in-text fallback), (2) **merge** into the conversation (later values override, enabling corrections and "what if" questions), (3) **unit conversion in code** (monthly income → annual, monthly debt → DTI, years → months), (4) **validation in code**: missing required fields → follow-up question; ambiguous input → clarifying question (including any "annual" income under $10,000); values outside the training range or a term other than 36/60 → explanation, no prediction; off-topic → scope message, (5) **prediction** by the exported model, with per-feature contributions (XGBoost `pred_contribs`), (6) **explanation**.
- **Grounded explanations:** Code writes every fact (probability, comparison with the typical borrower, factors, assumptions, caveat). The LLM writes a summary and one "why" sentence per factor via a tool call. Code rejects any LLM sentence that contains a number or uses wording that contradicts the stated direction (a keyword check), and substitutes a pre-written domain reason. Only factors that move the estimate by about 1 percentage point or more are listed, each with its typical value. Effects that run against the usual direction (e.g. an above-typical credit score adding risk through interactions with other features) get a neutral, accurate sentence instead of a textbook explanation.
- **Why:** Live testing showed the LLM sometimes contradicted the model (calling lower-than-average risk "higher"), invented statistics, and explained factors in the wrong direction. Prompting alone didn't prevent this. Because every number, the factor list, and each factor's direction are written by code, the LLM cannot change them; its own sentences are filtered, keeping its role of explaining the result in domain context.
- **Failure handling:** If the LLM is unreachable, the user gets a retry message. If the explanation call fails, a complete template explanation is used. A startup check warns if the configured LLM model is no longer offered.

## D25. Docker
- **Decision:** `python:3.12-slim` (same Python as local development, D14) plus `libgomp1` for XGBoost. The image installs `requirements.txt` in its own layer (with a longer pip timeout and retries for slow connections) and copies only `configs/`, `src/`, `.streamlit/`, and the two model files. It runs as a non-root user with a healthcheck on Streamlit's `/_stcore/health`. The API key is passed at run time (`--env-file .env`) and never baked into the image; `.env` is in `.dockerignore`. `.dockerignore` also excludes `data/`, `.dvc/` (its cache holds copies of the data and model), the MLflow store, notebooks, tests, and docs, to keep the build context small. Verified: `docker run --rm credit-risk-assistant ls -a /app` lists only `.streamlit`, `configs`, `models`, `requirements.txt`, and `src`.
- **Why:** Anyone can run the app with `docker build` and `docker run` without installing Python dependencies. Environment values are stripped of whitespace as a safeguard: if `.env` is saved with Windows CRLF line endings, `--env-file` can pass a trailing `\r` into the API key, which would cause 401 errors only inside Docker. On Linux, `requirements.txt` installs `xgboost-cpu` (same version, CPU-only) through a platform marker: the standard Linux `xgboost` wheel pulls in a 336 MB NVIDIA GPU library the app never uses, which made the first Docker build time out. Windows and macOS keep the standard `xgboost` package.
