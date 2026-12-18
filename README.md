# Online Retail Business Intelligence Dashboard

An interactive Python portfolio project examining historical online retail sales, market and product performance, customer behaviour, and weekly revenue forecasting.

## Business questions

1. Which markets and merchandise products contribute most to recorded sales revenue, and how concentrated is revenue across them?
2. What do historical sales patterns, customer behaviour and a short-term weekly forecast suggest for operational planning?

The Executive Overview surfaces the key results. The remaining tabs provide supporting analysis and the data needed to explore the questions.

## Dataset

- Dataset: [Online Retail Data Set (Kaggle)](https://www.kaggle.com/datasets/vijayuv/onlineretail).
- Source file: `OnlineRetail.csv`.
- Expected columns: `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`.
- Period covered by the original project: 1 December 2010 to 9 December 2011.
- Currency: GBP (£).

Download the original CSV from the source and place it beside `app_final.py`. The original dataset is not bundled in this package. The application also accepts a gzip-compressed version named `OnlineRetail.csv.gz`.

## Dashboard features

- Executive Overview: filtered KPIs, monthly revenue, leading markets and product insights.
- Sales Trends: daily, weekly and monthly revenue, growth, moving averages, order volume and units.
- Geography: world revenue map, market rankings and UK/international breakdown.
- Products: revenue and quantity rankings, dynamic Pareto analysis and CSV export.
- Customers: repeat purchases, revenue concentration, percentile-based RFM segmentation and customer segment export.
- Forecast: Saturday–Friday weekly revenue, chronological hold-out model comparison, Naive versus damped Holt trend model, adjustable forecast horizon and CSV export.
- Statistics: descriptive statistics at line and invoice level, distribution charts, customer-ID coverage and correlation matrix.
- Data Explorer: literal-text search, sorting, paginated records and CSV export.

## Data preparation and interpretation

The dashboard calculates line revenue as quantity multiplied by unit price. It excludes missing key sales fields, non-positive quantities and prices, and cancelled invoice numbers. Consequently, revenue refers to **recorded positive sales**, not net sales after returns, profit, or cash collected. Non-merchandise stock codes (DOT, POST and M) are excluded from merchandise-specific rankings and RFM analysis. Missing customer IDs are retained in sales analysis but excluded from identified-customer measures.

The global filters apply to the selected date range, countries and merchandise descriptions. When a product filter is active, invoice-level totals comprise only matching transaction lines. A description is not necessarily a unique stock code. RFM scores are relative to the filtered sample, rather than verified churn outcomes.

Forecasting excludes calendar-incomplete boundary weeks and requires sufficient history. Hold-out MAE determines the winning model; RMSE, WAPE and MAPE provide additional context. The hold-out comparison is used for selection and is not independent final validation. MAPE excludes zero-actual-revenue weeks. Forecasts do not account for annual seasonality, promotions, inventory or future market events. They are estimates rather than guaranteed results.

## Run locally (Windows)

Open the project folder in Visual Studio Code with the dataset in the same folder.

```powershell
py -m pip install -r requirements.txt
py -m streamlit run app_final.py
```

The app opens locally, usually at http://localhost:8501. On systems using the `python` command, substitute `python` for `py`.

## Deployment checklist

1. Create a GitHub repository that contains the application, requirements, README and the dataset (subject to the source's applicable terms). Add the analysis notebook if available and intended for submission.
2. For a large dataset, use a gzip-compressed copy with the exact name `OnlineRetail.csv.gz`. The original CSV and compressed CSV are both recognised; only one is required.
3. Connect the repository to Streamlit Community Cloud. Select `app_final.py` as the application entry point. Python 3.12 is a recommended deployment environment if offered.
4. Verify the resulting public dashboard URL in a private/incognito browser. Test date, country and product filters and all eight tabs.
5. Submit the public dashboard URL, GitHub repository URL and the Kaggle dataset URL.

## Technologies

Python · Streamlit · Pandas · NumPy · Plotly · Statsmodels
