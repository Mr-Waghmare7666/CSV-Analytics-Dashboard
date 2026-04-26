# Adaptive Data Analytics Dashboard

A professional Python portfolio project using **pandas**, **matplotlib**, **seaborn**, and **streamlit** for analyzing **any CSV domain** (sports, food, market, products, company, crops, and more).

## Project Structure

- `data/ipl_sample_data.csv` - Default sample dataset
- `analysis.py` - Generic batch analysis + chart generation for any CSV
- `dashboard.py` - Interactive adaptive Streamlit dashboard
- `requirements.txt` - Python dependencies

## Features

- Uploads and analyzes any CSV schema dynamically
- Automatically detects numeric, categorical, and datetime columns
- Generates adaptive visualizations in `analysis.py`:
  - Missing values chart
  - Correlation heatmap
  - Category frequency chart
  - Numeric distribution
  - Time trend (if date column exists)
- Streamlit dashboard with:
  - CSV upload support
  - Dynamic filters based on detected columns
  - Filtered table and auto insights
  - Adaptive visualizations (distribution, categories, correlation, scatter, trend)
- Clean dark-themed animated UI for portfolio presentation

## Setup

1. Create and activate a virtual environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run Analysis Script

```powershell
python analysis.py
```

To analyze a custom dataset:

```powershell
python analysis.py --csv path\to\your_data.csv
```

The script prints summary tables and saves charts in the `outputs/` folder.

## Run Streamlit Dashboard

```powershell
streamlit run dashboard.py
```

Then open the local URL shown in terminal (usually `http://localhost:8501`).

In the dashboard sidebar, upload your own CSV file and the app will auto-adapt analysis and charts.
