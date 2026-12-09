# Bank Complaint Insights

What are bank customers complaining about, which problems end in compensation, and can complaints be routed automatically? This project answers those questions with NLP on real complaints from the CFPB Consumer Complaint Database, and turns the results into recommendations for a (fictional) bank's customer service team.

**Live demo:** https://bank-complaint-insights.vercel.app

See [docs/project_brief.md](docs/project_brief.md) for the business questions, stakeholders and deliverables.

## Status
- [x] Project brief
- [x] Data download and preparation pipeline (tested)
- [x] First data analysis (`reports/eda_summary.md`): 1,047,189 bank complaints, 01/2023-12/2026
- [x] Complaint texts from the CFPB narratives archive: 78,284 bank complaints, Jan-Feb 2025
- [x] Template detection: 60.6% are mass-submitted near-duplicates (relief rate 0.7% vs 12.8%)
- [x] Topic model of individual complaints: 16 named topics with relief rates (`reports/topics/summary.md`)
- [x] Routing classifier: TF-IDF + logistic regression, macro F1 0.85 on a later time period; 64% of complaints auto-routed at 94% accuracy (`reports/routing/summary.md`)
- [x] Relief-risk analysis: logistic regression, ROC AUC 0.74; the top 20% of the queue holds 43% of relief cases (`reports/relief/summary.md`)
- [ ] Power BI dashboard
- [x] Live web demo on Vercel: https://bank-complaint-insights.vercel.app (`index.html` + `api/analyze.py`)
- [x] Streamlit demo: paste a complaint, get template check, team, topic and relief-risk queue position (`app/streamlit_app.py`)
- [ ] Management deck (DE/EN) and recorded presentation

## Data
[CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/), public domain. The bulk export is about 375 MB zipped. Only complaints about bank products received since 01/2023 are kept.

The CFPB stopped publishing complaint narratives on 14 August 2026, so the current export has no text column. Texts published up to that date are in the CFPB's official [narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/).

## Run it
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
$env:PYTHONPATH = "src"
.venv\Scripts\python -m complaints.download   # ~375 MB
.venv\Scripts\python -m complaints.prepare    # writes data/processed/bank_complaints.parquet
.venv\Scripts\python -m complaints.eda        # writes reports/eda_summary.md and charts
# put an archive zip in data/raw/archive/ first (CFPB narratives archive)
.venv\Scripts\python -m complaints.texts           # bank complaints with text
.venv\Scripts\python -m complaints.duplicates      # flags template complaints
.venv\Scripts\python -m complaints.topics 16       # TF-IDF + NMF topic model
.venv\Scripts\python -m complaints.topic_summary   # named topics + relief rates
.venv\Scripts\python -m complaints.routing         # team routing classifier
.venv\Scripts\python -m complaints.relief          # relief-risk model and drivers
.venv\Scripts\streamlit run app\streamlit_app.py  # demo app
.venv\Scripts\python -m pytest
```

## Project layout
```
app/              Streamlit demo
src/complaints/   download, preparation, models and the analyzer service used by the app
tests/            pytest tests
docs/             project brief, later the management deck
reports/          analysis output and charts
data/             raw and processed data (not in git)
```
