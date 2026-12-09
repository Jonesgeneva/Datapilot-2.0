<div align="center">

# 🧭 DataPilot 2.0

### AI-Powered, Voice-Enabled Data Analytics and Insight Generation System

*From raw CSV to trusted, explained decisions, in minutes.*

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![ECharts](https://img.shields.io/badge/Apache_ECharts-charts-AA344D)
![Voice](https://img.shields.io/badge/Voice-Web_Speech_API-4F46E5)
![Status](https://img.shields.io/badge/Status-9_phases_complete-success)

![DataPilot landing page](docs/images/01-landing.png)

</div>

> Final-year B.Tech (Artificial Intelligence and Data Science) project
> **Team:** [JONES GENEVA D] · [MALINI M] · [PRIYA DHARSHINI S] · [RAKSHANI D] | **Guide:** [Dr.V KAMALAVENI] | **[SRI SHAKTHI INSTITUTE OF ENGINEERING AND TECHNOLOGY]**, 2026

---

## 📑 Contents

[About](#-about-the-project) · [Principles](#-design-principles) · [Features](#-features-and-screenshots) · [Architecture](#-architecture) · [Workflow](#-how-it-works) · [Tech stack](#-tech-stack) · [Run it](#-getting-started) · [Structure](#-project-structure) · [Results](#-results) · [Limitations](#-limitations-and-future-work) · [Team](#-team)

---

## 🎯 About the project

Most people hold their data in spreadsheets, but turning it into decisions needs several tools and skills: one for cleaning, one for statistics, one for charts, one for prediction and one for writing the report. Spreadsheets give no quality checks, programming needs code, and AI chat tools can give answers that cannot be traced to a calculation.

**DataPilot** puts the whole journey into one local workspace. A user uploads a CSV file and the system:

1. **Profiles and cleans** the data
2. **Explores** it with statistics and interactive charts
3. **Assesses** its quality with an AI Analyst health score
4. **Answers questions** typed or spoken in plain English
5. **Predicts** values with machine-learning models, honestly compared with a baseline
6. **Exports** a secure PDF, HTML or CSV report

DataPilot 3.0 is a complete rebuild of our earlier Streamlit version (DataPilot 2.0). It now has a FastAPI back end and a custom single-page web interface, and was built and tested in nine phases.

## 🧱 Design principles

| Principle | What it means |
| :--- | :--- |
| **Every number is computed** | Nothing is invented. If a result was not calculated, the app shows *"not generated"*. |
| **Traceable answers** | The question engine is rule-based (10 question types, no SQL, no `eval`), so each answer can be traced to a pandas calculation. |
| **No data leakage** | Preprocessing is fitted on training rows only, inside scikit-learn pipelines. Models are compared with a naive baseline and warnings are shown. |
| **User stays in control of voice** | Consent first, review the text before it runs, and only text (never audio) reaches the server. |
| **Secure reports** | HTML escaping, a sandboxed preview, safe file names and CSV formula protection. |
| **No stored data** | No database. Sessions live in memory and are discarded afterwards. |
| **Scales gracefully** | Files above 25 MB are read in 10,000-row chunks, up to a 200 MB upload limit. |

## ✨ Features and screenshots

### 1. Upload and profile
Drag and drop a CSV, or load the demo data. DataPilot shows rows, columns, missing cells, duplicates, memory use and a completeness ring.

![Overview](docs/images/02-overview.png)

### 2. Data Studio: clean the data
Toggle a preprocessing pipeline (missing values, duplicates, outliers, encoding, scaling) and see a **before / after** comparison with an execution log.

![Data Studio](docs/images/03-studio.png)

### 3. Insights: explore the data
Descriptive statistics, key findings, column classification and correlation heatmaps (Pearson, Spearman, Kendall).

![Insights](docs/images/04-insights.png)

### 4. Visualize: seven interactive chart types
Histogram with density curve, box plot, bar chart, scatter with trend line, heatmap, compare and missing-value chart. Charts redraw live.

![Visualize](docs/images/05-visualize.png)

### 5. AI Analyst: data health score
A 0 to 100 health score with an executive assessment, risks, fixes and hypotheses. Every statement comes from a calculated value.

![AI Analyst](docs/images/06-ai-analyst.png)

### 6. Ask Data: questions by typing or voice
Ask "show top 3 orders by profit" or "how many rows where sales_amount > 500". The app shows the answer and the method used.

![Ask Data](docs/images/07-ask-data.png)

**Voice with consent.** Speech recognition runs in the browser. The user must agree first, then reviews the recognised text before anything runs.

![Voice consent](docs/images/voice-consent.png)

### 7. Predict Lab: machine learning, honestly
Choose a target column. DataPilot detects regression or classification, trains the models, and compares them on held-out data against a naive baseline, with leakage warnings.

![Predict](docs/images/08-predict.png)

![Model comparison](docs/images/09-model-compare.png)

### 8. Report: share your findings
Select sections, preview live, and download a PDF, HTML or CSV report.

![Report](docs/images/10-report.png)

## 🏗️ Architecture

DataPilot has three layers: a browser application, a FastAPI service, and Python analytics modules, joined by an in-memory session store.

![Architecture](docs/images/architecture.png)

<details>
<summary><b>More diagrams (click to expand)</b></summary>

**Data flow**
![Data flow](docs/images/dataflow.png)

**Question engine: no SQL, no code generation**
![Query engine](docs/images/query-engine.png)

**Voice path: audio stays in the browser**
![Voice flow](docs/images/voice-flow.png)

**Predictive pipeline**
![Predictive pipeline](docs/images/predictive-pipeline.png)

**Report generation: one collection step, three renderers**
![Report generation](docs/images/report-generation.png)

</details>

## 🔄 How it works

```
Upload CSV ─► Profile ─► Preprocess ─► Explore (EDA) ─► Visualize
                                            │
                                            ├─► AI Analyst (health score, findings)
                                            ├─► Ask Data (typed or spoken question ─► pandas answer)
                                            └─► Predict Lab (pipeline ─► metrics vs baseline)
                                                              │
                                                              ▼
                                                  Report (PDF / HTML / CSV)
```

## 🛠️ Tech stack

| Layer | Technologies |
| :--- | :--- |
| **Back end** | Python, FastAPI, uvicorn, pydantic |
| **Data and ML** | pandas, NumPy, scikit-learn |
| **Charts and reports** | Apache ECharts (browser), Matplotlib, seaborn, ReportLab, python-docx |
| **Front end** | Vanilla JavaScript (ES modules), HTML, CSS |
| **Voice** | Web Speech API (browser) |
| **Testing** | pytest, Node.js test runner, Playwright |

## 🚀 Getting started

**Requirements:** Python 3.10 or newer (developed on 3.13). Use Chrome or Edge for voice input.

```bash
# 1. Clone
git clone https://github.com/Jonesgeneva/Datapilot-2.0.git
cd Datapilot-2.0/DATAPILOT

# 2. (Optional) virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 3. Install
pip install -r requirements.txt

# 4. Run
python run.py
```

Open **http://127.0.0.1:8000**. Charts, fonts and icons are bundled, so it works offline.

**Quick demo:** load `data/sample_retail_orders.csv` → Data Studio → Insights → Visualize → Ask Data (typed, then spoken) → Predict Lab → export the Report.

**Run the tests:**
```bash
python -m pytest tests -q -p no:cacheprovider
```

## 📂 Project structure

```
DATAPILOT/
├── run.py            Start the server
├── app.py            Legacy Streamlit version (DataPilot 2.0)
├── requirements.txt  Dependencies
├── server/           FastAPI app: routes, charts, prediction, voice, reports
├── modules/          Analytics: loader, preprocessor, EDA, visualizer, AI analyst, NL query
├── utils/            Configuration
├── web/              Front end (HTML, CSS, JavaScript, bundled libraries)
├── data/             Sample CSV files
└── tests/            Python, JavaScript and browser tests
```

## 📊 Results

On the demonstration data (640 rows, held-out 20% test split):

| Model (target: profit) | R² | RMSE | MAE |
| :--- | :---: | :---: | :---: |
| Linear | 0.821 | 53.56 | 28.19 |
| Decision tree | 0.890 | 41.97 | 23.38 |
| **Random forest** | **0.906** | **38.70** | **18.33** |
| Naive baseline | n/a | 126.48 | 79.46 |

![Model results](docs/images/results-models.png)

- **Performance:** upload, preprocessing and EDA take under 0.3 s at 100,000 rows. Forest training takes 13.4 s at 50,000 rows (single runs on a 2-CPU machine).
- **Honest reporting:** the two classification targets in the demo data are not predictable from the other columns, and DataPilot says so through warnings instead of showing accuracy alone.
- **Caveat:** the demo data is synthetic and profit is tied to sales amount, so the high R² is partly built in.

## ⚠️ Limitations and future work

**Known limitations**
- Sessions are in memory only: no login, no HTTPS, nothing is saved.
- Questions are understood in English only.
- Voice was tested with a scripted speech mock, not real microphones. In Chromium, the browser vendor's service hears the audio.
- Browser tests ran in Chromium only. In chunk mode only counts and aggregates are available.

**Future enhancements**
- Authentication and optional storage
- Cross-validation and model tuning
- Offline speech recognition (Whisper-class)
- Multilingual questions
- Time-series and multi-table analysis

## 👥 Team

| Member | Role |
| :--- | :--- |
| [MALINI M] | [Role, data upload, profiling and preprocessing] |
| [JONES GENEVA D] | [Role,architecture, API, EDA, charts, AI analyst, question engine] |
| [PRIYA DHARSHINI S] | [Role,voice and predictive models] |
| [RAKSHANI D] | [Role,reports and testing] |




