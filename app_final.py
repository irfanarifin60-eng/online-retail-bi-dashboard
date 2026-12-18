from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Online Retail BI Dashboard",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.3rem; padding-bottom: 2rem;}
      [data-testid="stMetric"] {
        background: rgba(120, 120, 120, .08);
        padding: 12px;
        border-radius: 9px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_CANDIDATES = [
    BASE_DIR / "OnlineRetail.csv",
    BASE_DIR / "OnlineRetail.csv.gz",
    BASE_DIR / "cleaned_online_retail.csv",
    BASE_DIR / "cleaned_online_retail.csv.gz",
]
NON_MERCH_CODES = {"DOT", "POST", "M"}
REQUIRED_COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country",
]


def locate_dataset():
    for candidate in DATA_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


@st.cache_data(show_spinner="Loading and cleaning the retail dataset...")
def load_data(file_path, modified_time):
    path = Path(file_path)
    # pandas infers compression from the filename; both CSV and CSV.GZ
    # need to support the original dataset's possible legacy encoding.
    try:
        data = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        data = pd.read_csv(path, encoding="latin1", low_memory=False)

    data.columns = [str(c).strip() for c in data.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    data["InvoiceNo"] = data["InvoiceNo"].astype("string").str.strip()
    data["StockCode"] = data["StockCode"].astype("string").str.strip().fillna("Unknown")
    data["Description"] = data["Description"].astype("string").str.strip().fillna("Unknown product")
    data["Country"] = data["Country"].astype("string").str.strip().fillna("Unknown")
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")

    for col in ["Quantity", "UnitPrice", "CustomerID"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data["Revenue"] = data["Quantity"] * data["UnitPrice"]
    data = data.dropna(
        subset=["InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice", "Revenue"]
    )
    data = data[
        (data["Quantity"] > 0)
        & (data["UnitPrice"] > 0)
        & (data["Revenue"] > 0)
    ].copy()
    data = data[
        ~data["InvoiceNo"].str.upper().str.startswith("C", na=False)
    ].copy()

    if data.empty:
        raise ValueError("No valid sales transactions remain after cleaning.")
    return data


dataset_path = locate_dataset()
if dataset_path is None:
    st.error(
        "Dataset not found. Put OnlineRetail.csv in the same folder as app_final.py. "
        "The app also accepts OnlineRetail.csv.gz, cleaned_online_retail.csv or cleaned_online_retail.csv.gz."
    )
    st.stop()

try:
    df = load_data(str(dataset_path), dataset_path.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

# Sidebar filters
st.sidebar.title("Dashboard Filters")
st.sidebar.caption("Leave countries or products empty to show all.")

min_date = df["InvoiceDate"].min().date()
max_date = df["InvoiceDate"].max().date()

def reset_filters():
    st.session_state["retail_date_filter"] = (min_date, max_date)
    st.session_state["retail_country_filter"] = []
    st.session_state["retail_product_filter"] = []

date_choice = st.sidebar.date_input(
    "Invoice date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
    key="retail_date_filter"
)

all_countries = sorted(
    df["Country"].dropna().astype(str).unique().tolist()
)

selected_countries = st.sidebar.multiselect(
    "Countries",
    all_countries,
    default=[],
    key="retail_country_filter"
)

all_products = sorted(
    df.loc[
        ~df["StockCode"].astype(str).str.upper().isin(NON_MERCH_CODES),
        "Description"
    ].dropna().astype(str).unique().tolist()
)

selected_products = st.sidebar.multiselect(
    "Products",
    all_products,
    default=[],
    key="retail_product_filter"
)

st.sidebar.button(
    "Reset all filters",
    on_click=reset_filters
)

# Validate the selected date range
if not isinstance(date_choice, (tuple, list)) or len(date_choice) != 2:
    st.info("Please select both a start date and an end date.")
    st.stop()

start_date, end_date = date_choice

# Apply filters
filtered = df[
    df["InvoiceDate"].dt.date.between(start_date, end_date)
].copy()

if selected_countries:
    filtered = filtered[
        filtered["Country"].isin(selected_countries)
    ]

if selected_products:
    filtered = filtered[
        filtered["Description"].isin(selected_products)
    ]

if filtered.empty:
    st.warning("No records match the selected filters. Please change your selection.")
    st.stop()

merch = filtered[
    ~filtered["StockCode"].astype(str).str.upper().isin(NON_MERCH_CODES)
].copy()

# Main heading and KPI cards
revenue = filtered["Revenue"].sum()
orders = filtered["InvoiceNo"].nunique()
units = filtered["Quantity"].sum()
customers = filtered["CustomerID"].nunique()
product_count = filtered["StockCode"].nunique()
aov = revenue / orders if orders else 0

st.markdown("""
<style>
.retail-header {
    background: linear-gradient(110deg, #0F172A, #115E59);
    padding: 28px 32px;
    border-radius: 14px;
    border: 1px solid #2DD4BF;
    margin-bottom: 20px;
}

.retail-header h1 {
    color: #FFFFFF;
    font-size: 36px;
    margin: 0;
    padding: 0;
    line-height: 1.2;
}

.retail-header p {
    color: #B2DFDB;
    font-size: 16px;
    margin-top: 12px;
    margin-bottom: 0;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(45, 212, 191, 0.35);
    border-radius: 12px;
    padding: 16px;
}

[data-testid="stMetricValue"] {
    color: #2DD4BF;
}
</style>

<div class="retail-header">
    <h1>Online Retail Business Intelligence Dashboard</h1>
    <p>Sales Performance · Market Intelligence · Customer Analytics · Revenue Forecasting</p>
</div>
""", 
unsafe_allow_html=True)
st.info(
    "**Business questions**  \n"
    "Which countries and products contribute most to revenue? "
    "What do sales trends and short-term forecasts indicate for business planning?"
)

def compact_kpi(value, decimals=0):
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.2f}K"
    return f"{value:,.{decimals}f}"

kpi_cols = st.columns(6)

kpis = [
    ("Total Revenue", f"£{compact_kpi(revenue, 2)}"),
    ("Orders", f"{orders:,.0f}"),
    ("Units Sold", compact_kpi(units)),
    ("Customers", f"{customers:,.0f}"),
    ("Avg. Order Value", f"£{aov:,.2f}"),
    ("Products", f"{product_count:,.0f}")
]

for col, (label, value) in zip(kpi_cols, kpis):
    col.metric(label, value)

st.caption(
    f"{len(filtered):,} transaction lines | "
    f"{start_date:%d %b %Y} – {end_date:%d %b %Y} | Currency: GBP (£)"
)

overview, trends, geography, products, customer_tab, forecast, stats_tab, data_tab = st.tabs(
    ["Executive Overview", "Sales Trends", "Geography", "Products", "Customers",
     "Forecast", "Statistics", "Data Explorer"]
)

# Executive overview
with overview:
    monthly = (
        filtered.set_index("InvoiceDate")
        .resample("MS")["Revenue"]
        .sum()
        .reset_index()
    )
    country_totals = (
        filtered.groupby("Country", as_index=False)["Revenue"]
        .sum()
        .nlargest(10, "Revenue")
        .sort_values("Revenue")
    )

    left, right = st.columns(2)

    # Monthly revenue and moving average
    complete_month = (
        (monthly["InvoiceDate"] >= pd.Timestamp(start_date))
        & (monthly["InvoiceDate"] + pd.offsets.MonthEnd(0)
           <= pd.Timestamp(end_date))
    )

    monthly["MovingAverage"] = (
        monthly["Revenue"]
        .where(complete_month)
        .rolling(3, min_periods=3)
        .mean()
    )

    fig_monthly = px.line(
        monthly, x="InvoiceDate", y="Revenue",
        markers=True,
        title="Monthly Revenue Performance"
    )

    fig_monthly.update_traces(
        name="Monthly Revenue",
        showlegend=True,
        line=dict(color="#2DD4BF", width=3),
        marker=dict(size=7)
    )

    fig_monthly.add_scatter(
        x=monthly["InvoiceDate"],
        y=monthly["MovingAverage"],
        name="3-Month Moving Average",
        mode="lines",
        line=dict(color="#FBBF24", width=2, dash="dash")
    )

    fig_monthly.update_layout(
        xaxis_title="Month",
        yaxis_title="Revenue (£)",
        yaxis_tickprefix="£",
        hovermode="x unified",
        legend=dict(orientation="h"),
        height=420
    )

    left.plotly_chart(
        fig_monthly, width="stretch",
        key="overview_monthly_revenue"
    )

    left.caption(
        "Moving average uses three complete months. "
        "Partial months should not be compared directly "
        "with complete months."
    )

    # Top-performing countries
    country_totals["RevenueLabel"] = country_totals["Revenue"].map(
        lambda v: f"£{compact_kpi(v, 2)}"
    )

    fig_country = px.bar(
        country_totals,
        x="Revenue",
        y="Country",
        orientation="h",
        title="Top 10 Countries by Revenue",
        text="RevenueLabel"
    )

    fig_country.update_traces(
        marker_color=[
            "#2DD4BF" if v == country_totals["Revenue"].max()
            else "#527E8B"
            for v in country_totals["Revenue"]
        ],
        textposition="outside",
        textfont_size=11,
        cliponaxis=False,
        hovertemplate="%{y}<br>Revenue: £%{x:,.2f}<extra></extra>"
    )

    fig_country.update_layout(
        xaxis_title="Revenue (£)",
        yaxis_title="",
        xaxis_tickprefix="£",
        height=420
    )

    if not country_totals.empty:
        fig_country.update_xaxes(
            range=[
                min(0, country_totals["Revenue"].min()) * 1.25,
                max(1, country_totals["Revenue"].max() * 1.25)
            ]
        )

    right.plotly_chart(
        fig_country, width="stretch",
        key="overview_top_countries"
    )
    right.caption("The leading market is highlighted in teal.")

    st.subheader("Key Business Insights")

    insight1, insight2, insight3 = st.columns(3)

    # Leading market
    if not country_totals.empty and revenue > 0:
        leading_market = country_totals.loc[
            country_totals["Revenue"].idxmax()
        ]

        market_share = leading_market["Revenue"] / revenue * 100

        insight1.markdown("**Leading Market**")
        insight1.info(
            f"{leading_market['Country']} generates "
            f"{market_share:.1f}% of revenue "
            "within the current selection."
        )

    # Highest-performing complete month
    full_months = monthly.loc[complete_month]

    insight2.markdown("**Peak Sales Period**")

    if not full_months.empty:
        peak_month = full_months.loc[
            full_months["Revenue"].idxmax()
        ]

        insight2.info(
            f"{peak_month['InvoiceDate']:%B %Y} recorded "
            f"the highest complete-month revenue of "
            f"£{compact_kpi(peak_month['Revenue'], 2)}."
        )
    else:
        insight2.info("No complete month is available for comparison.")

    # Highest-performing product
    product_insights = (
        merch.groupby("Description")["Revenue"]
        .sum()
        .sort_values(ascending=False)
    )

    insight3.markdown("**Leading Product**")

    if not product_insights.empty:
        insight3.info(
            f"{product_insights.index[0]} generated "
            f"£{compact_kpi(product_insights.iloc[0], 2)} "
            "in revenue within the current selection."
        )
    else:
        insight3.info("No merchandise data is available.")

    st.caption(
        "Customer counts include only records with a known Customer ID."
    )    

# Sales trends
with trends:
    monthly_summary = (
        filtered.set_index("InvoiceDate")
        .resample("MS")
        .agg(
            Revenue=("Revenue", "sum"),
            Orders=("InvoiceNo", "nunique"),
            Units_Sold=("Quantity", "sum"),
        )
        .reset_index()
    )
    st.subheader("Interactive Sales Performance")

    view = st.radio(
        "View sales by",
        ["Daily", "Weekly", "Monthly"],
        index=2,
        horizontal=True,
        key="sales_period_view"
    )

    frequency = {
        "Daily": "D",
        "Weekly": "W-MON",
        "Monthly": "MS"
    }[view]

    period_start = pd.Timestamp(start_date)

    if view == "Weekly":
        period_start -= pd.Timedelta(days=period_start.weekday())
    elif view == "Monthly":
        period_start = period_start.replace(day=1)

    timeline = pd.date_range(
        period_start,
        pd.Timestamp(end_date),
        freq=frequency
    )

    period_summary = (
        filtered.set_index("InvoiceDate")
        .resample(frequency, label="left", closed="left")
        .agg(
            Revenue=("Revenue", "sum"),
            Orders=("InvoiceNo", "nunique"),
            Units_Sold=("Quantity", "sum")
        )
        .reindex(timeline, fill_value=0)
        .rename_axis("InvoiceDate")
        .reset_index()
    )

    period_end = period_summary["InvoiceDate"]

    if view == "Weekly":
        period_end = period_end + pd.Timedelta(days=6)
    elif view == "Monthly":
        period_end = period_end + pd.offsets.MonthEnd(0)

    complete = (
        (period_summary["InvoiceDate"] >= pd.Timestamp(start_date))
        & (period_end <= pd.Timestamp(end_date))
    )

    complete_revenue = period_summary.loc[complete, "Revenue"]

    growth = "N/A"

    if len(complete_revenue) >= 2 and complete_revenue.iloc[-2] > 0:
        change = (
            complete_revenue.iloc[-1] / complete_revenue.iloc[-2] - 1
        ) * 100
        growth = f"{change:+.1f}%"

    peak = "N/A"

    if not complete_revenue.empty and complete_revenue.max() > 0:
        peak = f"£{compact_kpi(complete_revenue.max(), 2)}"

    m1, m2, m3 = st.columns(3)
    m1.metric("Latest Complete-Period Growth", growth)
    m2.metric("Peak Complete-Period Revenue", peak)
    m3.metric("Periods Displayed", len(period_summary))

    window = st.slider(
        "Moving average window (periods)",
        min_value=2,
        max_value=12,
        value=3,
        key="sales_average_window"
    )

    period_summary["MovingAverage"] = (
        period_summary["Revenue"]
        .where(complete)
        .rolling(window, min_periods=window)
        .mean()
    )

    fig = px.line(
        period_summary,
        x="InvoiceDate",
        y="Revenue",
        markers=True,
        title=f"{view} Revenue Trend"
    )

    fig.update_traces(
        name="Revenue",
        showlegend=True,
        line=dict(color="#2DD4BF", width=3)
    )

    fig.add_scatter(
        x=period_summary["InvoiceDate"],
        y=period_summary["MovingAverage"],
        name=f"{window}-Period Moving Average",
        mode="lines",
        line=dict(color="#FBBF24", dash="dash")
    )

    fig.update_layout(
        xaxis_title="Period Start",
        yaxis_title="Revenue (£)",
        yaxis_tickprefix="£",
        hovermode="x unified",
        legend=dict(orientation="h")
    )

    st.plotly_chart(
        fig, width="stretch",
        key="trend_dynamic_revenue"
    )

    st.caption(
        "Growth and moving averages use complete periods only. "
        "Growth is unavailable when the preceding revenue is zero."
    )

    c1, c2 = st.columns(2)

    fig_orders = px.bar(
        period_summary,
        x="InvoiceDate",
        y="Orders",
        title=f"{view} Order Volume",
        color_discrete_sequence=["#2DD4BF"]
    )

    fig_units = px.bar(
        period_summary,
        x="InvoiceDate",
        y="Units_Sold",
        title=f"{view} Units Sold",
        color_discrete_sequence=["#60A5FA"]
    )

    c1.plotly_chart(
        fig_orders, width="stretch",
        key="trend_dynamic_orders"
    )

    c2.plotly_chart(
        fig_units, width="stretch",
        key="trend_dynamic_units"
    )

    st.subheader("Monthly Summary Table")
    st.dataframe(
        monthly_summary.rename(
            columns={
                "InvoiceDate": "Month",
                "Revenue": "Revenue (£)",
                "Units_Sold": "Units Sold",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

# Geography
with geography:

    st.subheader("Global Market Intelligence")

    country_summary = (
        filtered.groupby("Country", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Orders=("InvoiceNo", "nunique"),
            Units_Sold=("Quantity", "sum"),
            Customers=("CustomerID", "nunique")
        )
        .sort_values("Revenue", ascending=False)
    )

    market_revenue = country_summary["Revenue"].sum()

    country_summary["MarketShare"] = (
        country_summary["Revenue"] / market_revenue * 100
        if market_revenue > 0 else 0
    )

    uk_sales = country_summary.loc[
        country_summary["Country"] == "United Kingdom",
        "Revenue"
    ].sum()

    other_names = ["Unspecified", "European Community"]

    other_sales = country_summary.loc[
        country_summary["Country"].isin(other_names),
        "Revenue"
    ].sum()

    international_sales = (
        market_revenue - uk_sales - other_sales
    )

    g1, g2, g3 = st.columns(3)

    g1.metric("Markets Served", len(country_summary))
    g2.metric("UK Revenue", f"£{compact_kpi(uk_sales, 2)}")
    g3.metric(
        "International Revenue",
        f"£{compact_kpi(international_sales, 2)}"
    )

    # Interactive world revenue map
    map_data = country_summary.copy()

    map_data["MapCountry"] = map_data["Country"].replace({
        "EIRE": "Ireland",
        "RSA": "South Africa",
        "USA": "United States"
    })

    map_data = map_data[
        ~map_data["Country"].isin([
            "Unspecified",
            "European Community",
            "Channel Islands"
        ])
    ]

    fig_map = px.choropleth(
        map_data,
        locations="MapCountry",
        locationmode="country names",
        color="Revenue",
        hover_name="Country",
        hover_data={
            "Revenue": ":,.2f",
            "Orders": ":,",
            "MarketShare": ":.2f",
            "MapCountry": False
        },
        color_continuous_scale=[
            "#A7F3D0",
            "#2DD4BF",
            "#0F766E",
            "#064E3B"
        ],
        title="Global Revenue Distribution"
    )

    fig_map.update_geos(
        projection_type="natural earth",
        showframe=False,
        showcoastlines=True,
        showcountries=True,
        showland=True,
        landcolor="#30363D",
        countrycolor="#667085",
        bgcolor="rgba(0,0,0,0)"
    )

    fig_map.update_layout(height=480)

    st.plotly_chart(
        fig_map,
        width="stretch",
        key="geography_world_map"
    )

    st.caption(
        "The map shows recognised countries. Regional "
        "and unspecified records remain in the revenue table."
    )

    # Adjustable market ranking
    st.subheader("Country Revenue Rankings")

    max_countries = min(20, len(country_summary))

    if max_countries > 1:
        top_n = st.slider(
            "Number of countries to display",
            1,
            max_countries,
            min(10, max_countries),
            key="geo_top_n"
        )
    else:
        top_n = 1

    top_countries = (
        country_summary.head(top_n)
        .sort_values("Revenue")
        .copy()
    )

    top_countries["RevenueLabel"] = top_countries["Revenue"].map(
        lambda v: f"£{compact_kpi(v, 2)}"
    )

    fig_rank = px.bar(
        top_countries,
        x="Revenue",
        y="Country",
        orientation="h",
        text="RevenueLabel",
        title=f"Top {top_n} Markets by Revenue",
        color_discrete_sequence=["#2DD4BF"]
    )

    fig_rank.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    if not top_countries.empty:
        fig_rank.update_xaxes(
            range=[
                0,
                max(1, top_countries["Revenue"].max() * 1.25)
            ]
        )

    fig_rank.update_layout(
        xaxis_title="Revenue (£)",
        yaxis_title="",
        height=500
    )

    # UK versus international revenue
    market_mix = pd.DataFrame({
        "Market": [
            "United Kingdom",
            "International",
            "Other / Unspecified"
        ],
        "Revenue": [
            uk_sales,
            international_sales,
            other_sales
        ]
    })

    market_mix = market_mix[market_mix["Revenue"] > 0]

    fig_mix = px.pie(
        market_mix,
        names="Market",
        values="Revenue",
        hole=0.6,
        title="UK vs International Revenue",
        color_discrete_sequence=[
            "#2DD4BF",
            "#60A5FA",
            "#FBBF24"
        ]
    )

    fig_mix.update_traces(
        textinfo="percent+label"
    )

    left_geo, right_geo = st.columns([3, 2])

    left_geo.plotly_chart(
        fig_rank,
        width="stretch",
        key="geography_rankings"
    )

    right_geo.plotly_chart(
        fig_mix,
        width="stretch",
        key="geography_market_mix"
    )

    st.subheader("Detailed Market Performance")

    st.dataframe(
        country_summary.rename(columns={
            "Revenue": "Revenue (£)",
            "Units_Sold": "Units Sold",
            "MarketShare": "Revenue Share (%)"
        }).round(2),
        width="stretch",
        hide_index=True
    )

# Products
with products:

    st.subheader("Product Performance Intelligence")

    if merch.empty or merch["Description"].dropna().empty:
        st.warning("No merchandise records are available.")

    else:
        product_summary = (
            merch.groupby("Description", as_index=False)
            .agg(
                Revenue=("Revenue", "sum"),
                Units_Sold=("Quantity", "sum"),
                Orders=("InvoiceNo", "nunique")
            )
            .sort_values("Revenue", ascending=False)
        )

        best_revenue = product_summary.loc[
            product_summary["Revenue"].idxmax()
        ]

        best_quantity = product_summary.loc[
            product_summary["Units_Sold"].idxmax()
        ]

        p1, p2, p3 = st.columns(3)

        p1.metric(
            "Highest Product Revenue",
            f"£{compact_kpi(best_revenue['Revenue'], 2)}"
        )
        p1.caption(best_revenue["Description"])

        p2.metric(
            "Highest Units Sold",
            compact_kpi(best_quantity["Units_Sold"])
        )
        p2.caption(best_quantity["Description"])

        p3.metric(
            "Product Descriptions",
            f"{len(product_summary):,}"
        )

        # Dynamic product rankings
        max_products = min(30, len(product_summary))

        if max_products > 1:
            top_n = st.slider(
                "Number of products to display",
                1,
                max_products,
                min(10, max_products),
                key="product_top_n"
            )
        else:
            top_n = 1

        top_revenue = (
            product_summary.nlargest(top_n, "Revenue")
            .sort_values("Revenue")
            .copy()
        )

        top_revenue["Label"] = top_revenue["Revenue"].map(
            lambda v: f"£{compact_kpi(v, 2)}"
        )

        fig_revenue = px.bar(
            top_revenue,
            x="Revenue",
            y="Description",
            orientation="h",
            text="Label",
            title=f"Top {top_n} Products by Revenue",
            color_discrete_sequence=["#2DD4BF"]
        )

        fig_revenue.update_traces(
            textposition="outside",
            cliponaxis=False
        )

        fig_revenue.update_layout(
            xaxis_title="Revenue (£)",
            yaxis_title="",
            height=max(420, top_n * 28 + 140)
        )

        fig_revenue.update_xaxes(
            range=[
                0,
                max(1, top_revenue["Revenue"].max() * 1.25)
            ]
        )

        st.plotly_chart(
            fig_revenue,
            width="stretch",
            key="product_revenue_rank"
        )

        top_quantity = (
            product_summary.nlargest(top_n, "Units_Sold")
            .sort_values("Units_Sold")
            .copy()
        )

        fig_quantity = px.bar(
            top_quantity,
            x="Units_Sold",
            y="Description",
            orientation="h",
            title=f"Top {top_n} Products by Quantity",
            color_discrete_sequence=["#60A5FA"]
        )

        fig_quantity.update_layout(
            xaxis_title="Units Sold",
            yaxis_title="",
            height=max(420, top_n * 28 + 140)
        )

        st.plotly_chart(
            fig_quantity,
            width="stretch",
            key="product_quantity_rank"
        )

        # Pareto analysis
        st.subheader("Product Revenue Concentration")

        pareto = product_summary[
            product_summary["Revenue"] > 0
        ].copy().reset_index(drop=True)

        if not pareto.empty:
            pareto["Rank"] = range(1, len(pareto) + 1)

            pareto["CumulativeShare"] = (
                pareto["Revenue"].cumsum()
                / pareto["Revenue"].sum() * 100
            )

            products_80 = pareto.loc[
                pareto["CumulativeShare"] >= 80,
                "Rank"
            ].iloc[0]

            percentage_80 = products_80 / len(pareto) * 100

            fig_pareto = px.line(
                pareto,
                x="Rank",
                y="CumulativeShare",
                title="Pareto Analysis of Product Revenue",
                color_discrete_sequence=["#2DD4BF"]
            )

            fig_pareto.add_hline(
                y=80,
                line_dash="dash",
                line_color="#FBBF24",
                annotation_text="80% of revenue"
            )

            fig_pareto.add_vline(
                x=products_80,
                line_dash="dot",
                line_color="#60A5FA"
            )

            fig_pareto.update_layout(
                xaxis_title="Products Ranked by Revenue",
                yaxis_title="Cumulative Revenue (%)",
                yaxis_range=[0, 105]
            )

            st.plotly_chart(
                fig_pareto,
                width="stretch",
                key="product_pareto_analysis"
            )

            st.info(
                f"{products_80:,} product descriptions "
                f"({percentage_80:.1f}% of revenue-generating "
                "product descriptions) account for approximately "
                "80% of positive merchandise revenue."
            )

        # Detailed performance table
        st.subheader("Detailed Product Performance")

        product_table = product_summary.rename(columns={
            "Revenue": "Revenue (£)",
            "Units_Sold": "Units Sold"
        }).round(2)

        st.dataframe(
            product_table,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download Product Analysis (CSV)",
            data=product_table.to_csv(index=False),
            file_name="product_analysis.csv",
            mime="text/csv",
            key="download_product_analysis"
        )

# Customers
with customer_tab:
    identified = filtered.dropna(subset=["CustomerID"]).copy()
    if identified.empty:
        st.warning("No identified customers are available for these filters.")
    else:
        customer_sales = (
            identified.groupby("CustomerID", as_index=False)
            .agg(
                Total_Revenue=("Revenue", "sum"),
                Total_Orders=("InvoiceNo", "nunique"),
                Total_Units=("Quantity", "sum"),
            )
        )
        repeat_rate = (customer_sales["Total_Orders"] > 1).mean() * 100
        top10 = customer_sales.nlargest(10, "Total_Revenue").copy()
        identified_revenue = customer_sales["Total_Revenue"].sum()
        top10_share = (
            top10["Total_Revenue"].sum() / identified_revenue * 100
            if identified_revenue else 0
        )

        m = st.columns(3)
        m[0].metric("Identified Customers", f"{len(customer_sales):,}")
        m[1].metric("Repeat Customer Rate", f"{repeat_rate:.2f}%")
        m[2].metric("Top 10 Share of Identified-Customer Revenue", f"{top10_share:.2f}%")

        top10["Customer ID"] = top10["CustomerID"].map(lambda x: str(int(x)))
        top10 = top10.sort_values("Total_Revenue")
        fig = px.bar(
            top10, x="Total_Revenue", y="Customer ID", orientation="h",
            text="Total_Revenue", title="Top 10 Customers by Total Revenue"
        )
        fig.update_traces(
            texttemplate="£%{x:,.0f}", textposition="outside", cliponaxis=False
        )
        fig.update_layout(xaxis_title="Revenue (£)", xaxis_tickprefix="£")
        st.plotly_chart(fig, use_container_width=True, key="customers_top_revenue")
        st.caption("Customer metrics exclude transactions without a CustomerID.")
# RFM Customer Segmentation
with customer_tab:

    st.divider()
    st.subheader("RFM Customer Segmentation")

    st.caption(
        "Customer segments based on purchase recency, "
        "frequency and monetary value."
    )

    rfm_source = merch.dropna(subset=["CustomerID"]).copy()

    rfm_source = rfm_source[
        (rfm_source["Quantity"] > 0)
        & (rfm_source["Revenue"] > 0)
        & ~rfm_source["InvoiceNo"].astype(str)
        .str.upper().str.startswith("C")
    ]

    if rfm_source["CustomerID"].nunique() < 5:
        st.info(
            "At least five identified customers are required "
            "for meaningful relative segmentation."
        )

    else:
        reference_date = (
            pd.Timestamp(end_date) + pd.Timedelta(days=1)
        )

        rfm = (
            rfm_source.groupby("CustomerID", as_index=False)
            .agg(
                LastPurchase=("InvoiceDate", "max"),
                Frequency=("InvoiceNo", "nunique"),
                Monetary=("Revenue", "sum")
            )
        )

        rfm["Recency"] = (
            reference_date - rfm["LastPurchase"].dt.normalize()
        ).dt.days

        def rfm_score(series, ascending=True):
            return np.ceil(
                series.rank(
                    method="average",
                    pct=True,
                    ascending=ascending
                ) * 5
            ).clip(1, 5).astype(int)

        rfm["R_Score"] = rfm_score(
            rfm["Recency"], ascending=False
        )

        rfm["F_Score"] = rfm_score(rfm["Frequency"])
        rfm["M_Score"] = rfm_score(rfm["Monetary"])

        def customer_segment(row):

            r = row["R_Score"]
            f = row["F_Score"]
            m = row["M_Score"]

            if r >= 4 and f >= 4 and m >= 4:
                return "Champions"

            elif r <= 2 and f >= 4:
                return "At Risk"

            elif r <= 2:
                return "Inactive"

            elif f >= 4:
                return "Loyal Customers"

            elif r >= 4:
                return "Potential Loyalists"

            else:
                return "Regular Customers"

        rfm["Segment"] = rfm.apply(
            customer_segment,
            axis=1
        )

        segment_summary = (
            rfm.groupby("Segment", as_index=False)
            .agg(
                Customers=("CustomerID", "nunique"),
                Revenue=("Monetary", "sum"),
                Median_Recency=("Recency", "median"),
                Median_Frequency=("Frequency", "median")
            )
            .sort_values("Revenue", ascending=False)
        )

        fig_segments = px.bar(
            segment_summary,
            x="Customers",
            y="Segment",
            orientation="h",
            color_discrete_sequence=["#2DD4BF"],
            title="Customer Segment Distribution"
        )

        fig_segment_revenue = px.bar(
            segment_summary,
            x="Revenue",
            y="Segment",
            orientation="h",
            color_discrete_sequence=["#60A5FA"],
            title="Revenue by Customer Segment"
        )

        rfm_left, rfm_right = st.columns(2)

        rfm_left.plotly_chart(
            fig_segments,
            width="stretch",
            key="rfm_customer_distribution"
        )

        rfm_right.plotly_chart(
            fig_segment_revenue,
            width="stretch",
            key="rfm_segment_revenue"
        )

        st.subheader("Customer Segment Summary")

        st.dataframe(
            segment_summary.round(2),
            width="stretch",
            hide_index=True
        )

        st.subheader("Customer Segment Explorer")

        selected_segment = st.selectbox(
            "Select customer segment",
            ["All Segments"] + sorted(
                rfm["Segment"].unique().tolist()
            ),
            key="rfm_segment_filter"
        )

        rfm_display = rfm.copy()

        if selected_segment != "All Segments":
            rfm_display = rfm_display[
                rfm_display["Segment"] == selected_segment
            ]

        st.dataframe(
            rfm_display.round(2),
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download RFM Analysis (CSV)",
            data=rfm_display.to_csv(index=False),
            file_name="rfm_customer_analysis.csv",
            mime="text/csv",
            key="download_rfm"
        )

        st.caption(
            "RFM segments are relative to the selected date, "
            "country and product filters. Only identified "
            "customers with positive merchandise purchases "
            "are included. These segments are heuristic "
            "classifications, not confirmed churn predictions."
        )
# Forecasting
with forecast:
    st.subheader("Revenue Forecasting and Model Evaluation")
    st.caption(
        "Weekly recorded positive-sales revenue; weeks run Saturday–Friday. "
        "Cancelled invoices and non-positive transactions were excluded during cleaning."
    )

    horizon = st.slider(
        "Forecast horizon (weeks)", 1, 12, 4,
        key="forecast_week_horizon"
    )

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    first_friday = start_ts + pd.Timedelta(days=(4 - start_ts.weekday()) % 7)
    last_friday = end_ts + pd.Timedelta(days=(4 - end_ts.weekday()) % 7)
    week_ends = pd.date_range(first_friday, last_friday, freq="W-FRI")

    weekly = (
        filtered.set_index("InvoiceDate")["Revenue"]
        .resample("W-FRI")
        .sum()
        .reindex(week_ends, fill_value=0)
        .astype(float)
    )
    # Only calendar-complete weeks within the selected date range are used.
    complete_weeks = (
        (weekly.index - pd.Timedelta(days=6) >= start_ts)
        & (weekly.index <= end_ts)
    )
    partial_weeks = int((~complete_weeks).sum())
    weekly = weekly.loc[complete_weeks].asfreq("W-FRI")

    st.caption(
        f"{len(weekly)} complete calendar weeks used; "
        f"{partial_weeks} boundary week(s) excluded. "
        "Weeks without matching transactions within the selected dates are zero-filled."
    )

    if len(weekly) < 12 or weekly.gt(0).sum() < 6:
        st.warning(
            "Forecasting requires at least 12 complete calendar weeks "
            "and sales in at least six weeks. Expand the date range or remove filters. "
            "These minimums are practical safeguards, not guarantees of predictive accuracy."
        )
    else:
        n_test = min(8, max(4, int(np.ceil(len(weekly) * 0.20))))
        train = weekly.iloc[:-n_test]
        actual = weekly.iloc[-n_test:]

        if train.gt(0).sum() < 4:
            st.warning(
                "Too few weeks with sales in the training period to fit a meaningful "
                "forecast. Expand the selected date range or remove filters."
            )
        else:
            def error_metrics(observed, predicted):
                observed = np.asarray(observed, dtype=float)
                predicted = np.asarray(predicted, dtype=float)
                errors = observed - predicted
                denominator = np.sum(np.abs(observed))
                nonzero = observed != 0

                return {
                    "MAE (£)": np.mean(np.abs(errors)),
                    "RMSE (£)": np.sqrt(np.mean(errors ** 2)),
                    "WAPE (%)": (
                        np.sum(np.abs(errors)) / denominator * 100
                        if denominator else np.nan
                    ),
                    "MAPE (%)": (
                        np.mean(np.abs(errors[nonzero] / observed[nonzero])) * 100
                        if nonzero.any() else np.nan
                    )
                }

            def fit_holt(series, periods):
                fitted = ExponentialSmoothing(
                    series,
                    trend="add",
                    damped_trend=True,
                    initialization_method="estimated"
                ).fit(optimized=True)
                predictions = np.asarray(fitted.forecast(periods), dtype=float)
                if not np.isfinite(predictions).all():
                    raise ValueError("Non-finite Holt predictions")
                # Revenue forecasts cannot be negative; use the same rule
                # for hold-out predictions and future forecasts.
                return np.maximum(predictions, 0)

            naive_name = "Naive Forecast"
            holt_name = "Holt Exponential Smoothing"

            predictions = {
                naive_name: pd.Series(
                    max(0, float(train.iloc[-1])), index=actual.index
                )
            }

            try:
                predictions[holt_name] = pd.Series(
                    fit_holt(train, n_test), index=actual.index
                )
            except Exception:
                st.warning("The Holt model could not be fitted to the training data.")

            scores = {
                name: error_metrics(actual, prediction)
                for name, prediction in predictions.items()
            }

            holdout_winner = min(scores, key=lambda name: scores[name]["MAE (£)"])
            forecast_model = holdout_winner

            if forecast_model == holt_name:
                try:
                    future_values = fit_holt(weekly, horizon)
                except Exception:
                    forecast_model = naive_name
                    future_values = np.repeat(max(0, float(weekly.iloc[-1])), horizon)
                    st.warning(
                        "Holt won the hold-out comparison but could not be refitted "
                        "on the complete series. The future forecast uses the Naive model."
                    )
            else:
                future_values = np.repeat(max(0, float(weekly.iloc[-1])), horizon)

            future_dates = pd.date_range(
                weekly.index[-1] + pd.Timedelta(days=7),
                periods=horizon, freq="W-FRI"
            )
            future = pd.Series(future_values, index=future_dates)

            st.success(f"Forecast model used: {forecast_model}")
            st.caption(
                f"Lowest hold-out MAE: {holdout_winner}. "
                f"Training: {len(train)} weeks; hold-out: {n_test} weeks "
                f"({actual.index[0]:%d %b %Y} to {actual.index[-1]:%d %b %Y})."
            )

            fc1, fc2, fc3, fc4 = st.columns(4)
            fc1.metric("Hold-out MAE", f"£{compact_kpi(scores[forecast_model]['MAE (£)'], 2)}")
            fc2.metric("Hold-out RMSE", f"£{compact_kpi(scores[forecast_model]['RMSE (£)'], 2)}")
            wape = scores[forecast_model]["WAPE (%)"]
            fc3.metric("Hold-out WAPE", f"{wape:.1f}%" if np.isfinite(wape) else "N/A")
            fc4.metric("Forecast Total", f"£{compact_kpi(future.sum(), 2)}")

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=weekly.index, y=weekly.values,
                mode="lines+markers",
                name="Actual weekly revenue",
                line=dict(color="#2DD4BF", width=3),
                marker=dict(size=5)
            ))

            comparison_colors = {
                naive_name: "#A5B4FC",
                holt_name: "#FBBF24"
            }
            for name, prediction in predictions.items():
                fig.add_trace(go.Scatter(
                    x=prediction.index, y=prediction.values,
                    mode="lines+markers",
                    name=f"{name} (hold-out)",
                    line=dict(
                        color=comparison_colors[name],
                        dash="dash",
                        width=3 if name == forecast_model else 2
                    )
                ))

            fig.add_trace(go.Scatter(
                x=future.index, y=future.values,
                mode="lines+markers",
                name=f"{horizon}-week future forecast",
                line=dict(color="#60A5FA", dash="dot", width=3)
            ))

            fig.add_vrect(
                x0=actual.index[0], x1=actual.index[-1],
                fillcolor="#FBBF24", opacity=0.09,
                line_width=0, layer="below"
            )
            fig.add_shape(
                type="line",
                x0=weekly.index[-1], x1=weekly.index[-1],
                y0=0, y1=1, yref="paper",
                line=dict(color="#60A5FA", dash="dot", width=2)
            )

            fig.update_layout(
                title="Actual Revenue, Hold-out Predictions and Future Forecast",
                xaxis_title="Week Ending (Friday)",
                yaxis_title="Revenue (£)",
                yaxis_tickprefix="£",
                hovermode="x unified",
                legend=dict(orientation="h"),
                height=500
            )
            st.plotly_chart(fig, width="stretch", key="forecast_weekly_revenue")

            st.caption(
                "The shaded area is the chronological hold-out period. "
                "Both model predictions were made without fitting to that period; "
                "the selected model is then refitted on all complete weeks."
            )

            st.subheader("Forecast Model Comparison")
            score_table = (
                pd.DataFrame(scores).T
                .reset_index()
                .rename(columns={"index": "Model"})
                .sort_values("MAE (£)")
            )
            st.dataframe(
                score_table.round(2),
                width="stretch",
                hide_index=True
            )

            if len(score_table) > 1:
                error_fig = px.bar(
                    score_table, x="Model", y="MAE (£)",
                    color="Model",
                    color_discrete_map=comparison_colors,
                    title="Hold-out Mean Absolute Error (Lower Is Better)"
                )
                error_fig.update_layout(
                    showlegend=False,
                    xaxis_title="",
                    yaxis_title="MAE (£)",
                    yaxis_tickprefix="£"
                )
                st.plotly_chart(error_fig, width="stretch", key="forecast_error_comparison")

            st.caption(
                "MAE and RMSE are in pounds. WAPE is absolute error divided by "
                "total absolute actual revenue. MAPE excludes weeks with zero actual revenue "
                f"({int((actual == 0).sum())} excluded); percentage errors are unavailable "
                "when their denominators are zero."
            )

            st.subheader(f"Next {horizon} Weeks: Revenue Forecast")
            future_table = future.rename("Forecast Revenue (£)").reset_index()
            future_table.columns = ["Week Ending", "Forecast Revenue (£)"]
            future_table["Week Ending"] = future_table["Week Ending"].dt.date
            future_table["Forecast Revenue (£)"] = future_table["Forecast Revenue (£)"].round(2)
            st.dataframe(future_table, width="stretch", hide_index=True)

            st.download_button(
                "Download Forecast (CSV)",
                data=future_table.to_csv(index=False),
                file_name="weekly_revenue_forecast.csv",
                mime="text/csv",
                key="download_weekly_forecast"
            )

            st.info(
                f"The {forecast_model} projects total recorded sales revenue "
                f"of £{future.sum():,.2f} over the next {horizon} weeks, "
                f"from the week ending {future.index[0]:%d %b %Y}."
            )
            st.warning(
                "Forecasts are model-based estimates, not guaranteed outcomes. "
                "The historical data span roughly one year, so recurring annual seasonality "
                "cannot be reliably estimated; the models do not include promotions, stock "
                "availability or other business drivers. The same hold-out sample selects "
                "the model, so its error is not an independent final validation. "
                "A calendar-complete week does not guarantee complete source records. "
                "If a trailing partial week was excluded, its forecast represents the "
                "whole week, not just the remaining days."
            )


# Statistical analysis
with stats_tab:
    st.subheader("Statistical Analysis and Data Quality")
    st.caption(
        "Understand the distribution of recorded sales, purchase sizes, "
        "and the coverage of identified customers in the current selection."
    )

    stats_orders = (
        filtered.groupby("InvoiceNo", as_index=False)
        .agg(
            Order_Revenue=("Revenue", "sum"),
            Order_Units=("Quantity", "sum"),
            Lines=("InvoiceNo", "size")
        )
    )

    known_id_lines = filtered["CustomerID"].notna().sum()
    id_coverage = known_id_lines / len(filtered) * 100

    stat1, stat2, stat3 = st.columns(3)
    stat1.metric("Median Order Revenue", f"£{stats_orders['Order_Revenue'].median():,.2f}")
    stat2.metric("Mean Order Revenue", f"£{stats_orders['Order_Revenue'].mean():,.2f}")
    stat3.metric("Known Customer ID Coverage", f"{id_coverage:.1f}%")

    statistic_series = {
        "Unit Price (£)": filtered["UnitPrice"],
        "Quantity per Line": filtered["Quantity"],
        "Line Revenue (£)": filtered["Revenue"],
        "Order Revenue (£)": stats_orders["Order_Revenue"],
        "Units per Order": stats_orders["Order_Units"]
    }

    st.subheader("Descriptive Statistics")
    descriptive = pd.DataFrame({
        label: series.describe(percentiles=[0.25, 0.5, 0.75, 0.95])
        for label, series in statistic_series.items()
    })
    descriptive.index = [
        "Observations", "Mean", "Standard Deviation", "Minimum",
        "25th Percentile", "Median", "75th Percentile",
        "95th Percentile", "Maximum"
    ]
    descriptive.loc["Skewness"] = [
        series.skew() for series in statistic_series.values()
    ]
    st.dataframe(descriptive.round(2), width="stretch")
    st.caption(
        "Line statistics describe individual transaction records. Order statistics "
        "aggregate by invoice; when a product is selected, an order total represents "
        "only its matching lines, not necessarily the full original invoice."
    )

    st.subheader("Sales Distribution")
    dist_metric = st.selectbox(
        "Measure",
        list(statistic_series.keys()), index=3,
        key="statistics_distribution_measure"
    )
    include_extremes = st.checkbox(
        "Include values above the 99th percentile",
        value=False, key="statistics_include_extremes"
    )
    dist_series = pd.to_numeric(
        statistic_series[dist_metric], errors="coerce"
    ).dropna()
    dist_series = dist_series[np.isfinite(dist_series)]
    if not dist_series.empty:
        p99 = dist_series.quantile(0.99)
        shown_values = (
            dist_series if include_extremes
            else dist_series[dist_series <= p99]
        )
        if not shown_values.empty:
            counts, edges = np.histogram(shown_values.to_numpy(dtype=float), bins=30)
            centres = (edges[:-1] + edges[1:]) / 2
            dist_fig = go.Figure(go.Bar(
                x=centres, y=counts,
                width=np.diff(edges) * 0.96,
                marker_color="#2DD4BF",
                customdata=np.column_stack((edges[:-1], edges[1:])),
                hovertemplate=(
                    "Bin: %{customdata[0]:,.2f}–%{customdata[1]:,.2f}"
                    "<br>Observations: %{y:,}<extra></extra>"
                )
            ))
            dist_fig.update_layout(
                title=f"Distribution of {dist_metric}",
                xaxis_title=dist_metric,
                yaxis_title="Observations",
                bargap=0.04, height=380
            )
            if "£" in dist_metric:
                dist_fig.update_xaxes(tickprefix="£")

            st.plotly_chart(
                dist_fig, width="stretch",
                key="statistics_distribution_chart"
            )
            excluded = len(dist_series) - len(shown_values)
            st.caption(
                f"Showing {len(shown_values):,} of {len(dist_series):,} observations. "
                f"{excluded:,} observations above the 99th percentile are outside "
                "this chart." if excluded else
                f"Showing all {len(shown_values):,} valid observations."
            )
    else:
        st.info("There are no valid observations for this measure.")

    st.subheader("Transaction-Level Correlations")
    numeric_lines = filtered[["UnitPrice", "Quantity", "Revenue"]].rename(
        columns={
            "UnitPrice": "Unit Price",
            "Quantity": "Quantity",
            "Revenue": "Line Revenue"
        }
    )
    correlation = numeric_lines.corr(method="pearson")
    if len(numeric_lines) > 1 and correlation.notna().any().any():
        heatmap = go.Figure(go.Heatmap(
            z=correlation.to_numpy(),
            x=correlation.columns.tolist(),
            y=correlation.index.tolist(),
            zmin=-1, zmax=1,
            colorscale=[
                [0, "#C2415B"], [0.5, "#334155"], [1, "#2DD4BF"]
            ],
            text=np.where(
                np.isfinite(correlation.to_numpy()),
                np.round(correlation.to_numpy(), 2).astype(str), "N/A"
            ),
            texttemplate="%{text}",
            colorbar=dict(title="Pearson r"),
            hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>"
        ))
        heatmap.update_layout(height=350)
        st.plotly_chart(
            heatmap, width="stretch",
            key="statistics_correlation_heatmap"
        )
    else:
        st.info("Insufficient variation to calculate meaningful correlations.")
    st.caption(
        "Correlation is not causation. Line revenue equals quantity multiplied "
        "by unit price, so correlations with revenue partly reflect that definition. "
        "Bulk purchases and other outliers can strongly influence Pearson correlations."
    )

    st.subheader("Interpretation")
    mean_order = stats_orders["Order_Revenue"].mean()
    median_order = stats_orders["Order_Revenue"].median()
    insight = (
        f"The average matching order revenue is £{mean_order:,.2f}, compared "
        f"with a median of £{median_order:,.2f}. "
    )
    if mean_order > median_order * 1.2:
        insight += (
            "The mean is substantially above the median, suggesting that larger "
            "purchases lift the average. Review the distribution before using "
            "the mean as a typical order value."
        )
    else:
        insight += (
            "Compare both measures with the distribution when interpreting a "
            "typical purchase."
        )
    st.info(insight)
    st.caption(
        "The analysis is descriptive, not causal. Cancelled invoices, non-positive "
        "quantities and prices, and incomplete key sales fields were excluded "
        "during cleaning. Missing customer IDs remain in sales totals."
    )


# Searchable data explorer
with data_tab:
    st.subheader("Transaction Data Explorer")
    st.caption(
        "Explore cleaned positive-sales records matching the sidebar filters. "
        "Search is case-insensitive and matches literal text."
    )

    explorer_columns = REQUIRED_COLUMNS + ["Revenue"]
    explorer_source = filtered.loc[:, explorer_columns]
    q = st.text_input(
        "Search transactions",
        placeholder="Invoice number, stock code, product, country or customer ID",
        key="retail_explorer_search"
    ).strip()

    if q:
        matching = pd.Series(False, index=explorer_source.index)
        for col in ["InvoiceNo", "StockCode", "Description", "Country"]:
            matching |= (
                explorer_source[col].astype("string")
                .str.contains(q, case=False, regex=False, na=False)
            )

        # Convert numeric customer identifiers to ordinary whole-number text.
        # Keep missing values missing; they should not match the word "nan".
        customer_text = (
            explorer_source["CustomerID"].astype("string")
            .str.replace(r"\.0$", "", regex=True)
        )
        matching |= customer_text.str.contains(
            q, case=False, regex=False, na=False
        )
        explorer_source = explorer_source.loc[matching]

    display_order = st.selectbox(
        "Sort by",
        ["Original dataset order", "Newest transactions", "Highest line revenue"],
        key="retail_explorer_sort"
    )
    if display_order == "Newest transactions":
        explorer_source = explorer_source.sort_values("InvoiceDate", ascending=False)
    elif display_order == "Highest line revenue":
        explorer_source = explorer_source.sort_values("Revenue", ascending=False)

    explorer_count = len(explorer_source)
    ex1, ex2 = st.columns(2)
    ex1.metric("Matching Records", f"{explorer_count:,}")
    ex2.metric(
        "Matching Revenue",
        f"£{compact_kpi(explorer_source['Revenue'].sum(), 2)}"
    )

    if explorer_count == 0:
        st.info("No records match the search. Try another term or change the filters.")
    else:
        page_size = st.selectbox(
            "Rows per page", [50, 100, 250, 500], index=1,
            key="retail_explorer_page_size"
        )
        total_pages = max(1, (explorer_count + page_size - 1) // page_size)

        if st.session_state.get("retail_explorer_page", 1) > total_pages:
            st.session_state["retail_explorer_page"] = 1

        if total_pages > 1:
            page = int(st.number_input(
                "Page", min_value=1, max_value=total_pages,
                value=1, step=1, key="retail_explorer_page"
            ))
        else:
            page = 1

        start_row = (page - 1) * page_size
        stop_row = min(start_row + page_size, explorer_count)

        st.caption(
            f"Showing records {start_row + 1:,}–{stop_row:,} of "
            f"{explorer_count:,} · Page {page:,} of {total_pages:,}"
        )

        explorer_page = explorer_source.iloc[start_row:stop_row].copy()
        st.dataframe(
            explorer_page,
            width="stretch",
            hide_index=True,
            column_config={
                "UnitPrice": st.column_config.NumberColumn(
                    "Unit Price (£)", format="£%.2f"
                ),
                "Revenue": st.column_config.NumberColumn(
                    "Line Revenue (£)", format="£%.2f"
                ),
                "CustomerID": st.column_config.NumberColumn(
                    "Customer ID", format="%.0f"
                ),
                "InvoiceDate": st.column_config.DatetimeColumn(
                    "Invoice Date", format="DD MMM YYYY, HH:mm"
                )
            }
        )

        st.download_button(
            "Download displayed page (CSV)",
            data=explorer_page.to_csv(index=False),
            file_name="retail_transactions_page.csv",
            mime="text/csv",
            key="download_explorer_page"
        )

        # Large exports are generated only when requested, avoiding a full
        # half-million-row CSV conversion on every interaction.
        if st.button(
            "Prepare all matching records for download",
            key="prepare_explorer_all"
        ):
            with st.spinner("Preparing matching transactions..."):
                export_csv = explorer_source.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download all matching records (CSV)",
                data=export_csv,
                file_name="retail_transactions_filtered.csv",
                mime="text/csv",
                key="download_explorer_all"
            )

    st.caption(
        "Customer IDs are dataset identifiers rather than contact details. "
        "Exports include only cleaned transactions that match the current filters and search."
    )

    st.markdown(
        "Dataset source: [Online Retail Data Set on Kaggle]"
        "(https://www.kaggle.com/datasets/vijayuv/onlineretail)."
    )

st.divider()
st.caption(
    "Online Retail Business Intelligence Dashboard | "
    "Python • Streamlit • Pandas • Plotly • Statsmodels"
)
