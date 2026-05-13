# Parcl AI – Real Estate Buyer Intelligence Platform
### Built for Parcl Co. Limited

A production-grade AI-powered buyer segmentation and investment intelligence dashboard.

---

## Features

- **AI Clustering Engine** — KMeans + PCA with 5 buyer segments
- **Prediction Center** — Random Forest classifier with segment probability scores
- **EDA Analytics** — Histograms, heatmaps, violin plots, sunbursts, treemaps
- **Geographic Intelligence** — World choropleth maps by buyer density & loan rate
- **AI Insights Engine** — Auto-generated business recommendations
- **Export & Reports** — CSV + Excel with segments, summaries, and insights

## Buyer Segments

| Segment | Description |
|---|---|
| First-Time Buyers | Young, home-oriented, loan-dependent |
| Global Investors | International, investment-focused |
| Corporate Buyers | B2B clients, bulk purchases |
| Luxury Investors | High satisfaction, premium units |
| Loan-Dependent Buyers | Financing-sensitive, mid-market |

---

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Place `clients.csv` and `properties.csv` in the `data/` folder.

---

## Project Structure

```
parcl_ai/
├── app.py                  # Main Streamlit application
├── requirements.txt
├── data/
│   ├── clients.csv
│   └── properties.csv
├── models/
│   └── ml_engine.py        # KMeans, PCA, RandomForest
├── utils/
│   ├── data_loader.py      # CSV ingestion & feature engineering
│   ├── charts.py           # Plotly chart factory
│   └── insights.py         # AI insight generator
└── styles/
    └── theme.py            # Global dark CSS
```

---

## Deployment

**Streamlit Cloud:**
1. Push to GitHub
2. Connect repo at share.streamlit.io
3. Set main file: `app.py`

**Docker:**
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.headless=true"]
```

---

## Data Schema

**clients.csv** — 2,000 buyer records  
`client_id, client_type, first_name, last_name, date_of_birth, gender, country, region, acquisition_purpose, satisfaction_score, loan_applied, referral_channel`

**properties.csv** — 10,000 transactions  
`listing_id, tower_number, transaction_date, unit_category, unit_number, floor_area_sqft, sale_price, listing_status, client_ref`
