import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
st.set_page_config(
    page_title="Sales Forecast Dashboard",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Sales Forecast Dashboard")
st.markdown("### Time Series Forecasting using Prophet and SARIMA")
try:
    daily = pd.read_csv("data/proceed/daily_sales.csv")
    prophet = pd.read_csv("data/proceed/prophet_forecast.csv")
    sarima = pd.read_csv("data/proceed/sarima_forecast.csv")
    comparison = pd.read_csv("data/proceed/model_comparison.csv")
except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()
daily["date"] = pd.to_datetime(daily["date"])
prophet["ds"] = pd.to_datetime(prophet["ds"])
st.subheader("📌 Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "💰 Total Sales",
        f"{daily['sales'].sum():,.0f}"
    )

with col2:
    st.metric(
        "📊 Average Daily Sales",
        f"{daily['sales'].mean():,.0f}"
    )

with col3:
    st.metric(
        "📈 Maximum Sales",
        f"{daily['sales'].max():,.0f}"
    )

with col4:
    st.metric(
        "📉 Minimum Sales",
        f"{daily['sales'].min():,.0f}"
    )

st.markdown("---")
st.subheader("📅 Dataset Overview")

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "Records",
        len(daily)
    )

with c2:
    st.metric(
        "Start Date",
        str(daily["date"].min().date())
    )

with c3:
    st.metric(
        "End Date",
        str(daily["date"].max().date())
    )

st.markdown("---")
st.subheader("📈 Historical Sales")

fig = px.line(
    daily,
    x="date",
    y="sales",
    title="Daily Sales Trend"
)

fig.update_layout(
    template="plotly_white",
    xaxis_title="Date",
    yaxis_title="Sales"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.markdown("---")
st.subheader("🤖 Prophet Forecast")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=daily["date"],
        y=daily["sales"],
        mode="lines",
        name="Actual Sales",
        line=dict(color="blue", width=2)
    )
)

fig.add_trace(
    go.Scatter(
        x=prophet["ds"],
        y=prophet["yhat"],
        mode="lines",
        name="Prophet Forecast",
        line=dict(color="green", width=2)
    )
)

fig.update_layout(
    template="plotly_white",
    title="Actual vs Prophet Forecast",
    xaxis_title="Date",
    yaxis_title="Sales"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.markdown("---")
st.subheader("📊 Prophet Confidence Interval")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=prophet["ds"],
        y=prophet["yhat_upper"],
        name="Upper Bound",
        line=dict(color="lightgreen"),
    )
)

fig.add_trace(
    go.Scatter(
        x=prophet["ds"],
        y=prophet["yhat_lower"],
        name="Lower Bound",
        fill="tonexty",
        line=dict(color="lightgreen"),
    )
)

fig.add_trace(
    go.Scatter(
        x=prophet["ds"],
        y=prophet["yhat"],
        name="Forecast",
        line=dict(color="green", width=3),
    )
)

fig.update_layout(
    template="plotly_white",
    title="Forecast Confidence Interval",
    xaxis_title="Date",
    yaxis_title="Sales",
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.subheader("📄 Prophet Forecast Data")

st.dataframe(
    prophet[
        [
            "ds",
            "yhat",
            "yhat_lower",
            "yhat_upper",
        ]
    ],
    use_container_width=True,
)

st.markdown("---")
st.subheader("📈 SARIMA Forecast")

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=daily["date"].tail(len(sarima)),
        y=daily["sales"].tail(len(sarima)),
        mode="lines",
        name="Actual",
        line=dict(color="blue", width=2),
    )
)
fig.add_trace(
    go.Scatter(
        x=daily["date"].tail(len(sarima)),
        y=sarima["predicted_mean"],
        mode="lines",
        name="SARIMA Forecast",
        line=dict(color="red", width=2),
    )
)

fig.update_layout(
    template="plotly_white",
    title="Actual vs SARIMA Forecast",
    xaxis_title="Date",
    yaxis_title="Sales",
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

st.subheader("⚔ Prophet vs SARIMA")

fig = go.Figure()


fig.add_trace(
    go.Scatter(
        x=daily["date"].tail(365),
        y=daily["sales"].tail(365),
        mode="lines",
        name="Actual",
        line=dict(color="black", width=3),
    )
)


fig.add_trace(
    go.Scatter(
        x=prophet["ds"].tail(365),
        y=prophet["yhat"].tail(365),
        mode="lines",
        name="Prophet",
        line=dict(color="green", width=2),
    )
)

fig.add_trace(
    go.Scatter(
        x=daily["date"].tail(365),
        y=sarima["predicted_mean"],
        mode="lines",
        name="SARIMA",
        line=dict(color="red", width=2),
    )
)

fig.update_layout(
    template="plotly_white",
    title="Actual vs Prophet vs SARIMA",
    xaxis_title="Date",
    yaxis_title="Sales",
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

st.subheader("🏆 Model Performance Comparison")

st.dataframe(comparison, use_container_width=True)

col1, col2, col3 = st.columns(3)

best_model = comparison.loc[comparison["RMSE"].idxmin()]

with col1:
    st.metric(
        "🥇 Best Model",
        best_model["Model"]
    )

with col2:
    st.metric(
        "Lowest RMSE",
        f"{best_model['RMSE']:.2f}"
    )

with col3:
    st.metric(
        "Lowest MAPE",
        f"{best_model['MAPE']:.2f}%"
    )

st.markdown("---")

fig = px.bar(
    comparison,
    x="Model",
    y="RMSE",
    color="Model",
    text="RMSE",
    title="RMSE Comparison"
)

fig.update_traces(textposition="outside")

st.plotly_chart(fig, use_container_width=True)

fig = px.bar(
    comparison,
    x="Model",
    y="MAE",
    color="Model",
    text="MAE",
    title="MAE Comparison"
)

fig.update_traces(textposition="outside")

st.plotly_chart(fig, use_container_width=True)


fig = px.bar(
    comparison,
    x="Model",
    y="MAPE",
    color="Model",
    text="MAPE",
    title="MAPE Comparison"
)

fig.update_traces(textposition="outside")

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

st.subheader("📥 Download Results")

c1, c2 = st.columns(2)

with c1:

    prophet_csv = prophet.to_csv(index=False)

    st.download_button(
        label="📈 Download Prophet Forecast",
        data=prophet_csv,
        file_name="prophet_forecast.csv",
        mime="text/csv",
    )

with c2:

    comparison_csv = comparison.to_csv(index=False)

    st.download_button(
        label="📊 Download Model Comparison",
        data=comparison_csv,
        file_name="model_comparison.csv",
        mime="text/csv",
    )

st.markdown("---")

st.subheader("📋 Executive Business Insights")

total_sales = daily["sales"].sum()
avg_sales = daily["sales"].mean()
max_sales = daily["sales"].max()

best_day = daily.loc[daily["sales"].idxmax(), "date"]

st.info(f"""
### 📈 Summary

• Total Revenue : **{total_sales:,.0f}**

• Average Daily Sales : **{avg_sales:,.0f}**

• Highest Daily Sales : **{max_sales:,.0f}**

• Best Sales Day : **{best_day.date()}**

• Best Forecasting Model : **{best_model['Model']}**

• RMSE : **{best_model['RMSE']:.2f}**

• MAPE : **{best_model['MAPE']:.2f}%**
""")

st.markdown("---")

st.subheader("💡 Business Recommendations")

st.success("""
✅ Maintain adequate inventory during high-demand periods.

✅ Increase promotional campaigns before seasonal peaks.

✅ Use the forecasting model for inventory and workforce planning.

✅ Monitor forecast accuracy regularly and retrain the model as new sales data becomes available.

✅ Integrate holiday and promotion information to further improve forecasting accuracy.
""")

st.markdown("---")

with st.expander("📁 Project Details"):

    st.write("""
### Technologies Used

- Python
- Pandas
- NumPy
- Plotly
- Streamlit
- Prophet
- Statsmodels (SARIMA)

### Project Workflow

✔ Data Collection

✔ Data Cleaning & Preprocessing

✔ Exploratory Data Analysis (EDA)

✔ Time Series Decomposition

✔ Stationarity Testing (ADF Test)

✔ Forecasting using Prophet

✔ Forecasting using SARIMA

✔ Model Evaluation (RMSE, MAE, MAPE)

✔ Interactive Streamlit Dashboard

### Business Objective

Develop a sales forecasting system to predict future sales trends using historical data and support inventory planning, budgeting, and business decision-making.
""")

st.markdown("---")

st.markdown(
    """
<div style="text-align:center">

### 📈 Sales Forecast Dashboard

Developed by **M SAI GANESH REDDY**

Python • Streamlit • Prophet • SARIMA • Plotly

</div>
""",
unsafe_allow_html=True,
)