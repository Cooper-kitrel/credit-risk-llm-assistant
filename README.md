# Loan Repayment Risk Assistant

An end-to-end ML application that estimates **the probability a personal loan will be repaid in full**. A user describes a loan in plain English; an LLM extracts the details, a trained XGBoost model makes the prediction, and the LLM explains the result in context, with every number and factor verified against the model's output.

> *"I want to borrow $15k over 3 years to pay off credit cards. I make $65k a year, my credit score is about 700, and I pay $900 a month on debts."*
>
> **→ 90% chance of repayment (10% chance of default), lower than average risk.** The typical borrower in the training data had a 20% chance of default. Lowering the risk: a 36-month term, the credit card payoff purpose, and a debt-to-income ratio of 16.6%…

**Demo:** [Watch the demo video](https://youtu.be/iGJp32o4otM)

---

## Contents
1. [Project description](#1-project-description)
2. [Dataset](#2-dataset)
3. [Setup](#3-setup)
4. [Usage](#4-usage)
5. [Architecture](#5-architecture)
6. [Results](#6-results)
7. [Reflection](#7-reflection)
8. [Repository structure](#8-repository-structure)

Every design decision is recorded with its reasoning in **[docs/DECISIONS.md](docs/DECISIONS.md)** (referenced below as D1-D25).

---

## 1. Project description

**What it does.** A chat assistant that turns a borrower's description of a loan into a calibrated repayment probability, explains which details raise or lower the risk compared with a typical borrower, and asks follow-up questions when information is missing, ambiguous, or outside what the model was trained on.

**Who it's for.** Prospective borrowers who want to understand how lenders are likely to view their application, and analysts or students exploring how application-time information relates to credit risk.

**What problem it solves.** Credit risk models usually require structured inputs and return a bare score. This tool accepts plain English, converts it reliably into the model's inputs, and explains the output in everyday terms, without letting the LLM invent or distort numbers.

**Not financial advice.** The model reflects historical Lending Club loans (2007-2018). It is a statistical risk estimate, not a lending decision.

---

## 2. Dataset

This project uses a dataset that is **not** on the course's suggested list:

| | |
|---|---|
| **Source** | [Lending Club Loan Data 2007-2018Q4](https://www.kaggle.com/datasets/wordsforthewise/lending-club) on Kaggle (`wordsforthewise/lending-club`), license CC0-1.0 |
| **File used** | `accepted_2007_to_2018Q4.csv.gz` (loans that were issued): 2,260,701 rows x 151 columns |
| **Prediction task** | Binary classification: will a loan be **repaid in full** (`Fully Paid`) or **default** (`Charged Off` / `Default`)? The model predicts P(default); the app reports P(repaid) = 1 - P(default) (D1, D2). |
| **After cleaning** | 1,322,293 completed, individual-applicant loans, 19.89% default rate, issued Jun 2007 - Dec 2018 (`reports/data_summary.json`) |

Key data decisions:
- **Only completed loans.** `Current`, `Late`, and `In Grace Period` loans have no known outcome and are dropped (D1).
- **Application-time features only (allowlist).** Columns recorded after the loan was issued (payments, recoveries, the latest FICO pull, hardship/settlement fields) would leak the outcome and make the model look far better than it could be on new applicants, so only 14 features known when someone applies are used (D3). Lending Club's own `grade`/`sub_grade` are excluded and `int_rate` is tested separately (D4). Geographic fields are excluded for fair-lending reasons (D20).
- **Leakage-safe splitting.** After row-level cleaning, the full dataset is split **60/20/20 (train/validation/test, stratified) before any exploration or fitting**, and a 300k-row sample (180k train / 60k validation / 60k test) is drawn across the splits. EDA, imputation, scaling, encoding, threshold tuning, and model selection use only train/validation; the test split is scored once at the end (D6, D7, D9).

---

## 3. Setup

Requires **Python 3.12** (3.14 is too new for some pinned packages, D14), Git, and optionally Docker.

### 3.1 Install
```powershell
git clone https://github.com/Cooper-kitrel/credit-risk-llm-assistant.git
cd credit-risk-llm-assistant
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt   # app + training + tests + dev tools (DVC, Kaggle CLI, Jupyter)
```
`requirements.txt` holds everything the pipeline, app, and tests need (all versions pinned); `requirements-dev.txt` adds development tools.

### 3.2 Configure the LLM API key
The app uses **Nebius Token Factory** (formerly Nebius AI Studio) through its OpenAI-compatible API (D13, D17).
```powershell
Copy-Item .env.example .env          # macOS/Linux: cp .env.example .env
```
Edit `.env` and set `NEBIUS_API_KEY` to your key (create one at tokenfactory.nebius.com -> API keys). `.env` is git-ignored and never copied into the Docker image. Check the connection:
```powershell
python -m src.llm_check
```

### 3.3 Get the data
With a Kaggle account, go to **Settings -> Legacy API Credentials -> Create Legacy API Key** and save `kaggle.json` to `~/.kaggle/` (Windows: `C:\Users\<you>\.kaggle\`). The pinned Kaggle CLI reads only the legacy key format. Then:
```powershell
kaggle datasets download -d wordsforthewise/lending-club -p data\raw
tar -xf data\raw\lending-club.zip -C data\raw
```
Move `accepted_2007_to_2018Q4.csv.gz` to `data\raw\` (it is inside a subfolder of the zip) and delete the rest. Alternatively, download the zip from the Kaggle page in a browser. The raw file is tracked with DVC (`data/raw/*.dvc`); it is never committed to Git. The Kaggle CLI may warn about an outdated API version; that warning is harmless.

---

## 4. Usage

### 4.1 Rebuild the model (about 5-10 minutes after download)
```powershell
python -m src.preprocess      # chunked load -> clean Parquet + reports/data_summary.json
python -m src.train           # 10 experiments, each logged to MLflow
python -m src.compare_runs    # mlflow.search_runs() -> ranks runs, applies the selection rule
python -m src.finalize        # calibration check, single test evaluation, out-of-time check, export
```
`src.finalize` writes `models/credit_risk_model.joblib` and `models/model_metadata.json` (the model is tracked with DVC, D18). Every experiment hyperparameter and pipeline setting comes from **`configs/config.yaml`**; none are hardcoded in the training code.

### 4.2 Run the app
```powershell
streamlit run src/app.py
```
Open **http://localhost:8501**. Describe a loan in one sentence, or click an example in the sidebar. Try:
- a complete description -> estimate, factor explanations, and assumed values
- `What if I chose 60 months instead?` -> updated estimate (the conversation remembers earlier details)
- `I need $20,000 and I make $80k a year` -> follow-up question for the missing details
- `I want 10k and I make 5000` -> asks whether $5,000 is per month or per year
- `I want a $100,000 loan over 4 years...` -> explains why it can't estimate that (outside the training range; terms must be 36 or 60 months)
- `What will the stock market do?` -> explains what the tool can and can't do

### 4.3 Run with Docker
After the model exists in `models/`:
```powershell
docker build -t credit-risk-assistant .
docker run --rm -p 8501:8501 --env-file .env credit-risk-assistant
```
The API key is passed at run time and is never part of the image (D25).

### 4.4 Explore experiments
```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open http://127.0.0.1:5000. The comparison table is also saved to `reports/experiment_comparison.md`.

### 4.5 Run the tests
```powershell
pytest tests/ -v
```
42 test cases (13 preprocessing, 8 model, 21 interface). They use synthetic data and a fake LLM, so they run in seconds without the dataset or an API key. Three of them check the real exported model, including **test-split ROC-AUC >= 0.68**; they run when the model exists and are skipped on a fresh clone, where the model file isn't present (39 pass, 3 skipped, 0 failures; D16).

---

## 5. Architecture

```mermaid
flowchart LR
    U[User message] --> E["1. Extract<br/>LLM tool call -> structured fields"]
    E --> M["2-3. Merge + convert units<br/>(code)"]
    M --> V{"4. Validate<br/>(code)"}
    V -- "missing / ambiguous /<br/>out of range / off-topic" --> Q[Follow-up or<br/>clarifying question]
    V -- complete --> P["5. Predict<br/>XGBoost pipeline -> P(default)<br/>+ per-feature contributions"]
    P --> X["6. Explain<br/>code writes facts; LLM adds context;<br/>code verifies every sentence"]
    X --> R[Response + metric cards]
```

**How the ML model and the LLM work together** (`src/assistant.py`, D24):
1. **Extract.** The LLM (`nvidia/Nemotron-3_5-Lightning`, reasoning disabled) is forced to call a tool whose schema lists the model's features, with categories restricted to the model's own values. The previous assistant question is included, so short answers like "700" are understood.
2. **Merge and convert in code.** Values accumulate across messages, so users can correct details or ask "what if". Monthly income -> annual, monthly debt payments -> DTI, years -> months are calculated in Python, not by the LLM.
3. **Validate in code.** Missing required fields produce a follow-up question; ambiguous values (e.g. an "annual" income under $10,000) produce a clarifying question; values outside the training range or a term other than 36/60 months produce an explanation and **no prediction**.
4. **Predict.** The exported scikit-learn pipeline (imputation, scaling, one-hot encoding fit on training data only, plus XGBoost) returns P(default). Per-feature contributions come from XGBoost's `pred_contribs`.
5. **Explain, grounded.** Code writes every fact: the probability, the comparison with the typical borrower, the factors (each with its typical value), the assumed values, and the caveat. The LLM writes a short summary and one "why" sentence per factor. Code rejects any LLM sentence that contains a number or uses wording that contradicts the factor's direction, and substitutes a pre-written domain explanation. Because the probability, comparison, factor list, and directions are always written by code, the LLM cannot change them; live testing showed it otherwise sometimes contradicted the model.

**Training pipeline:** `preprocess.py` (chunked load, cleaning, leakage-safe split) -> `train.py` (10 MLflow runs) -> `compare_runs.py` (`mlflow.search_runs()` + selection rule) -> `finalize.py` (calibration check, test evaluation, out-of-time check, export).

---

## 6. Results

### 6.1 Experiments (validation metrics drive every decision; test shown for reference)

| Run | Model | Features | Val ROC-AUC | Val PR-AUC | Val F1 | Val Brier | Test ROC-AUC |
|---|---|---|---|---|---|---|---|
| xgb_deep_weighted_es_int_rate | XGBoost | full + int_rate | 0.7120 | 0.3756 | 0.4294 | 0.2131 | 0.7110 |
| xgb_deep_weighted_es | XGBoost | full | 0.6968 | 0.3639 | 0.4166 | 0.2158 | 0.6944 |
| **xgb_deep_unweighted_es** | **XGBoost** | **full** | **0.6967** | **0.3628** | **0.4173** | **0.1462** | **0.6954** |
| xgb_shallow_weighted | XGBoost | full | 0.6962 | 0.3628 | 0.4167 | 0.2181 | 0.6943 |
| mlp_64_32 | MLP | full | 0.6943 | 0.3574 | 0.4163 | 0.1469 | 0.6938 |
| rf_leafreg_balanced_subsample | Random forest | full | 0.6926 | 0.3572 | 0.4129 | 0.2127 | 0.6890 |
| rf_shallow_balanced | Random forest | full | 0.6912 | 0.3564 | 0.4113 | 0.2169 | 0.6865 |
| logreg_baseline | Logistic regression | full | 0.6892 | 0.3533 | 0.4114 | 0.1473 | 0.6883 |
| logreg_strong_l2_balanced | Logistic regression | full | 0.6891 | 0.3525 | 0.4112 | 0.2226 | 0.6884 |
| xgb_deep_weighted_es_core | XGBoost | core (6 required) | 0.6837 | 0.3475 | 0.4054 | 0.2228 | 0.6768 |

All 10 runs as logged in MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`):

![MLflow experiment runs](docs/images/mlflow_runs.png)

### 6.2 Model selection (D22)
`src/compare_runs.py` applies a written rule: only `full`/`core` feature sets are eligible (the `int_rate` run measures how much Lending Club's own pricing adds and is not a candidate); runs within 0.002 ROC-AUC of the best are treated as tied (smaller than the ~0.003 standard error of a single AUC estimate at 60k validation rows); ties go to the lowest validation Brier score, because the app reports a probability. The three XGBoost runs were tied, and **`xgb_deep_unweighted_es`** won with a far better Brier score (0.1462 vs. 0.2158 and 0.2181).

### 6.3 Final model (test split, scored once)

| Metric | Value |
|---|---|
| ROC-AUC | **0.6954** |
| PR-AUC | **0.3565** (base rate 0.199) |
| F1 (default class) at threshold 0.204 | **0.4138** (precision 0.311, recall 0.619) |
| Brier score | **0.1466** (vs. 0.1593 for always predicting the base rate) |
| Expected calibration error | **0.0043** (no calibrator needed) |
| Out-of-time check (2012-2014 -> 2015, 36-month loans) | ROC-AUC 0.6608 in time vs. **0.6600** out of time |

Full details: `reports/final_model_metrics.json`, `reports/figures/07_final_model_test.png`.

### 6.4 Findings
- **About 0.70 ROC-AUC is what these application-time features support.** It matches the EDA learning curve (0.6988 at 180k training rows vs. 0.7023 with all 793k) and the forecast made before training (D3). No single feature exceeds 0.60 AUC on its own except Lending Club's `int_rate` (0.684), consistent with no leakage.
- **Class weighting did not help ranking.** Weighted vs. unweighted XGBoost: 0.6968 vs. 0.6967 ROC-AUC, but weighting inflated predicted probabilities (Brier 0.2158 vs. 0.1462; ECE ~0.25 vs. 0.004). Threshold tuning handles the imbalance instead (D8).
- **Lending Club's interest rate adds +0.015 AUC**, because it encodes the output of Lending Club's own credit model (D4).
- **Simplicity costs 0.013 AUC.** The 6 required inputs alone reach 0.6837, which is why the app invites users to add optional details.
- **The model is stable over time** (0.0008 AUC drop on a later year), and **maturity bias is visible** in the data: 2018 loans that had already finished show a 15.2% default rate vs. 23.2% for 2016, consistent with recent completed loans skewing toward early payoffs (D5).
- Model families ranked XGBoost > MLP > random forest > logistic regression, with modest gaps.

EDA and figures: [`notebooks/exploration.ipynb`](notebooks/exploration.ipynb), `reports/figures/`.

---

## 7. Reflection

**What I learned.**
- Preventing leakage turned out to be more about process than about any one line of code. I kept a list of only the features a lender would know on the application date, split the data before I looked at it, fit every learned step on the training set only, and scored the test set exactly once. I also learned to be suspicious of a score that looks too good. Lending Club's data has a lot of columns that quietly give away the answer.
- I wrote down how I would pick the final model before I looked at the results, and I'm glad I did. If I had just taken the highest AUC, I would have ended up with a model that leans on Lending Club's own interest rate and gives badly inflated probabilities.
- Coming from finance, I knew a risk number only means something if it's honest. In this project that became calibration: when a person sees "20% chance of default", about 20% of loans like theirs should actually default. For an app that shows people a probability, that matters as much as ranking loans in the right order.
- An LLM needs guardrails in code, not just in the prompt. When I tested the app live, the LLM called a lower-than-average risk "higher", made up statistics, and explained some factors backwards. Rewriting the prompt wasn't enough. What fixed it was moving every fact into code and checking each sentence the LLM writes before it reaches the user, while still letting the LLM do what it's good at: explaining in plain English.
- I finally understand how the MLOps pieces fit together. Git tracks the code, DVC tracks the large data and model files that don't belong in Git, and MLflow records every experiment so I can compare runs and pick a winner with code instead of by memory. Learning this the hard way helped too. Early on, I forgot to save my `.gitignore` and Git suddenly wanted to track over 37,000 files.
- Docker made a lot more sense once I had to use it. I learned how an image packages the app with its exact dependencies, how the container gets the API key from `.env` at run time without the key ever being baked into the image, and why something that works on my machine can still break inside a container.
- I learned to build an interface with Streamlit, which I hadn't used before. Turning a Python script into a chat app with a sidebar, result tiles and memory between messages was much quicker than I expected. Figuring out that Streamlit reruns the whole script after every click is what made `session_state` and caching click for me.

**What was challenging.**
- Lending Club has 151 columns, and many of them describe what happened after the loan was approved. They look harmless but would leak the outcome, so I had to go through them carefully.
- Getting the setup to be reproducible took longer than I expected. Even with pinned packages, things broke through dependencies I hadn't pinned: DVC failed with a newer `pathspec`, and MLflow broke with SQLAlchemy 2.1. On Linux, the XGBoost package pulled a 336 MB GPU library into the Docker build. A `.env` file saved on Windows also added a hidden `\r` to my API key inside Docker, which gave me a 401 error that took a while to track down. I pinned, worked around and documented each one.
- The LLM provider retired the course's default model (Llama 3.3 70B) partway through. The replacement "thinks out loud" by default, so I had to turn that off to get clean output my code could parse.
- Explaining the model honestly was harder than I thought. XGBoost looks at features together, so sometimes an above-average credit score still adds a little risk. Instead of letting the app give a textbook explanation that would be wrong, those cases get a neutral, accurate sentence.

**What I would improve with more time.**
- Run a proper hyperparameter search (for example with Optuna) and train on all 793k training rows. The learning curve suggests that's worth about +0.0035 AUC.
- Make out-of-time validation the main evaluation, and fix the maturity bias by giving every loan the same fixed window to show its outcome.
- Do a fairness audit across groups where the data allows it, and add data-drift monitoring (for example with Evidently) if the app were deployed.
- Set up GitHub Actions to run `pytest` and a Docker build on every push.
- Add overall explanations (SHAP summary plots) to the app, and deploy it publicly with rate limiting.

---

## 8. Repository structure

```
credit-risk-llm-assistant/
├── README.md
├── requirements.txt            # pinned: pipeline, app, tests (CPU-only XGBoost on Linux)
├── requirements-dev.txt        # + DVC, Kaggle CLI, Jupyter, seaborn
├── Dockerfile / .dockerignore
├── .env.example                # template for the API key (.env is git-ignored)
├── pytest.ini
├── .streamlit/config.toml
├── configs/config.yaml         # all data, split, experiment, selection, and LLM settings
├── src/
│   ├── preprocess.py           # chunked load, cleaning, split-then-sample, sklearn pipeline
│   ├── train.py                # 10 experiments with MLflow tracking
│   ├── evaluate.py             # metrics, threshold tuning, calibration, plots
│   ├── compare_runs.py         # mlflow.search_runs() + selection rule
│   ├── finalize.py             # calibration check, test evaluation, out-of-time check, export
│   ├── assistant.py            # LLM interface logic (extraction, validation, prediction, explanation)
│   ├── app.py                  # Streamlit UI
│   └── llm_check.py            # verifies the API key, model, and structured-output support
├── tests/                      # 42 test cases: preprocessing, model, interface
├── notebooks/exploration.ipynb # EDA on the training split + learning curve
├── reports/                    # data summary, experiment comparison, final metrics, figures
├── docs/DECISIONS.md           # every design decision and its reasoning (D1-D25)
├── models/                     # model_metadata.json in Git; model file tracked by DVC
└── data/                       # raw data tracked by DVC; processed data regenerated
```
