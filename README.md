# Employee Attrition Prediction System with Explainable AI (XAI)

Hybrid Heterogeneous Knowledge Graph (GAT) + ensemble machine learning pipeline with Push-Pull SHAP, LIME, and DiCE counterfactual explainability, an interactive Streamlit dashboard with a live What-If retention simulator, and a 24/7 HR email alerting service.

Evaluated against the 2026 Elsevier (*Acta Psychologica*) base paper benchmark protocol (Saurabh et al.) using a strict anti-leakage linear freeze-and-handoff workflow.

## Repository Structure

```text
hr-attrition-xai-gat/
├── data_graph/
│   └── raw/                 # WA_Fn-UseC_-HR-Employee-Attrition.csv
├── gat_model/               # GAT training, embeddings, attention insights
├── ml_xai/                  # Benchmarking, ensembles, artifacts/, XAI engine
├── app_alerts/              # Streamlit UI, HTML alert template, alert_service.py
├── .gitignore
├── requirements.txt
├── verify_setup.py
└── README.md
```

## Dataset

- **Source:** IBM HR Analytics Employee Attrition (`WA_Fn-UseC_-HR-Employee-Attrition.csv` from Kaggle)
- **Size:** 1,470 employee rows, 35 columns (~16% `Attrition = Yes`)
- **Path:** `data_graph/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv`

## Team Modules (Linear Freeze-and-Handoff Workflow)

Each stage freezes and verifies its real outputs at a Gate check before the next member builds on top of them.

- **Member 1 (`data_graph/` — Gate 1):** Data audit and cleaning, frozen `split_indices.json` (80:20 stratified split, `random_state=42`), JD-R/SDT feature engineering, seeded relational/temporal/VADER sentiment enrichment, 5-table WAL-mode SQLite DB (`hr_database.db`), Heterogeneous Knowledge Graph (`hr_knowledge_graph.pt`), and `feature_pipeline.py`.
- **Member 2 (`gat_model/` — Gate 2):** Leak-free 2-layer heterogeneous GAT (`train_mask` only), 16-dim employee embeddings, manager/project attention diagnostics (`gat_attention_insights.csv`), `fused_features.csv`, and `employee_gat_lookup.json`.
- **Member 3 (`ml_xai/` — Gate 3):** Base paper reproduction (AdaBoost, CatBoost, Logistic Regression via 5-fold stratified CV x 5 random seeds), VIF/PFI checks, Stage A (IBM-only) and Stage B (full GAT + temporal/sentiment) upgrades with calibration and threshold tuning, paired t-test, frozen `artifacts/` bundle, `xai_engine.py` (Push-Pull SHAP, LIME, DiCE), and `batch_score_all.py`.
- **Member 4 (`app_alerts/` — Gate 4 + Group Integration):** Streamlit dashboard, What-If simulator UI, HTML alert email template, `alert_service.py` (APScheduler + Gmail SMTP), deployment, UML diagrams, testing, and project report.

## Local Setup (Python 3.13.x)

Install pinned CPU PyTorch **before** `requirements.txt`.

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.8.0+cpu --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install -r requirements.txt
python verify_setup.py
```

### Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch==2.8.0+cpu --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install -r requirements.txt
python verify_setup.py
```

### macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch==2.8.0
pip install -r requirements.txt
python verify_setup.py
```

*Exact working sub-dependency versions from initial setup are recorded in `requirements-lock.txt` for reference/troubleshooting.*

## Team Git Rules

1. Always run `git pull` before starting work.
2. Never commit `.env` (Gmail App Password), `.venv/`, `__pycache__/`, or local temp files.
3. Do not edit another member's frozen Gate outputs without agreeing on the change and re-running the Gate check.