
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="Online Retail Sales & Customer Dashboard", layout="wide")
st.title("Online Retail: Daily Net Sales and Customer Insights")
st.caption("Dashboard for sales prediction, country performance, purchasing behaviour and retention.")

required_files = [
    "dashboard_country_summary.csv",
    "dashboard_retention_by_country.csv",
    "dashboard_daily_sales.csv",
    "dashboard_daily_customer_activity.csv",
    "dashboard_model_metrics.csv",
    "dashboard_test_predictions.csv",
    "dashboard_next_day_forecast.csv"
]
missing = [f for f in required_files if not Path(f).exists()]
if missing:
    st.error("Run all notebook cells first. Missing files: " + ", ".join(missing))
    st.stop()

country = pd.read_csv("dashboard_country_summary.csv", index_col=0)
retention = pd.read_csv("dashboard_retention_by_country.csv", index_col=0)
daily = pd.read_csv("dashboard_daily_sales.csv", index_col=0, parse_dates=True)
customer = pd.read_csv("dashboard_daily_customer_activity.csv", index_col=0, parse_dates=True)
metrics = pd.read_csv("dashboard_model_metrics.csv")
pred = pd.read_csv("dashboard_test_predictions.csv", parse_dates=["Date"])
forecast = pd.read_csv("dashboard_next_day_forecast.csv")

st.header("1. Sales overview")
c1, c2, c3 = st.columns(3)
c1.metric("Historical net sales", f"{daily.iloc[:, 0].sum():,.2f}")
c2.metric("Countries in dataset", f"{len(country):,}")
c3.metric("Next-day forecast", f"{forecast.iloc[0]['PredictedDailyNetSales']:,.2f}")

st.line_chart(daily.iloc[:, 0])
st.subheader("Next-day prediction")
st.write(f"Forecast date: **{forecast.iloc[0]['ForecastDate']}**")
st.write(f"Selected model: **{forecast.iloc[0]['SelectedModel']}**")

st.header("2. Country performance")
st.dataframe(country.sort_values("NetSales", ascending=False), use_container_width=True)
st.bar_chart(country.sort_values("NetSales", ascending=False).head(15)["NetSales"])

st.header("3. Customer purchasing activity")
st.line_chart(customer[["ActiveCustomers", "NewCustomers", "ReturningCustomers"]])
st.line_chart(customer[["Invoices", "QuantityPurchased", "AverageInvoiceValue"]])

st.header("4. Customer retention")
st.caption("Retention is grouped by the customer's first-purchase country. Blank cells mean a cohort-age result was not available.")
st.dataframe((retention * 100).round(1), use_container_width=True)
st.bar_chart(retention)

st.header("5. Machine-learning performance")
st.dataframe(metrics.sort_values("RMSE"), use_container_width=True)
st.bar_chart(metrics.set_index("Model")[["RMSE"]])
st.subheader("Actual versus predicted sales on the held-out test period")
chart = pred.set_index("Date")[["ActualNetSales", "PredictedNetSales"]]
st.line_chart(chart)

st.info("Interpret the model using the metrics and test-period plots. A forecast is an estimate, not a guarantee.")
