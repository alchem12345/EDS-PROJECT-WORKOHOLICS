
from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
st.set_page_config(page_title="StockSense M5",page_icon="📦",layout="wide")
st.title("📦 StockSense")
st.caption("Retail demand intelligence and uncertainty-aware inventory planning · M5 Walmart dataset")

def load(name):
    p=OUT/name
    return pd.read_csv(p) if p.exists() else None

weekly=load("weekly_department_sales.csv")
metrics=load("rolling_backtest_metrics.csv")
bt=load("rolling_backtest_predictions.csv")
final=load("final_holdout_predictions.csv")
policy=load("inventory_policy_test.csv")
hol=load("holiday_analysis.csv")
desc=load("department_descriptive_stats.csv")
meta_path=OUT/"run_metadata.json"
meta=json.loads(meta_path.read_text()) if meta_path.exists() else {}

if weekly is None:
    st.warning("No M5 outputs found yet. Download the M5 files into data/raw/ and run `python build_stocksense_m5.py`.")
    st.markdown("See `README.md` for download instructions.")
    st.stop()

stores=sorted(weekly.store_id.unique()) if "store_id" in weekly.columns else ["CA_1"]
store=st.sidebar.selectbox("Store",stores)
store_weekly=weekly[weekly.store_id==store] if "store_id" in weekly.columns else weekly
departments=sorted(store_weekly.dept_id.unique())
dept=st.sidebar.selectbox("Department",departments)
dept_df=store_weekly[store_weekly.dept_id==dept].sort_values("date")
st.sidebar.write(f"Analysed stores: **{', '.join(meta.get('stores',[store]))}**")
st.sidebar.write(f"History: **{meta.get('date_start','')} → {meta.get('date_end','')}**")

latest=float(dept_df.units.iloc[-1])
avg=float(dept_df.units.mean())
peak=float(dept_df.units.max())
c1,c2,c3,c4=st.columns(4)
c1.metric("Weeks observed",len(dept_df))
c2.metric("Average weekly units",f"{avg:,.0f}")
c3.metric("Latest weekly units",f"{latest:,.0f}")
c4.metric("Historical peak",f"{peak:,.0f}")

tab1,tab2,tab3,tab4,tab5=st.tabs(["Overview","Statistical analysis","Forecast evaluation","Inventory planner","Methodology & limitations"])
with tab1:
    st.subheader(f"Weekly unit sales · {store} / {dept}")
    st.plotly_chart(px.line(dept_df,x="date",y="units",title="Weekly department demand (units)"),use_container_width=True)
    if desc is not None:
        st.dataframe(desc[(desc.store_id==store)&(desc.dept_id==dept)],use_container_width=True,hide_index=True)
    st.caption("M5 records units sold. Sales are used as a proxy for demand; true unmet demand and on-hand inventory are not observed.")

with tab2:
    st.subheader("Seasonality and event analysis")
    monthly=dept_df.assign(month_period=pd.to_datetime(dept_df.date).dt.month).groupby("month_period",as_index=False).units.mean()
    st.plotly_chart(px.bar(monthly,x="month_period",y="units",title="Average weekly units by calendar month"),use_container_width=True)
    if hol is not None:
        st.markdown("**Event-week vs non-event-week comparison**")
        st.dataframe(hol[(hol.store_id==store)&(hol.dept_id==dept)],use_container_width=True,hide_index=True)
        st.caption("Mann–Whitney test with Benjamini–Hochberg adjustment across departments. Observational association, not causation.")

with tab3:
    st.subheader("Rolling-origin backtest")
    if metrics is not None:
        m=metrics[(metrics.store_id==store)&(metrics.dept_id==dept)].sort_values("MAE")
        st.dataframe(m,use_container_width=True,hide_index=True)
        st.plotly_chart(px.bar(m,x="model",y="MAE",title="MAE by forecasting model (lower is better)"),use_container_width=True)
    if bt is not None:
        b=bt[(bt.store_id==store)&(bt.dept_id==dept)]
        st.plotly_chart(px.scatter(b,x="actual",y="prediction",color="model",title="Backtest: predicted vs actual weekly units"),use_container_width=True)
    if final is not None:
        f=final[(final.store_id==store)&(final.dept_id==dept)]
        st.markdown("**Untouched final four-week holdout**")
        st.dataframe(f,use_container_width=True,hide_index=True)

with tab4:
    st.subheader("Uncertainty-aware inventory planning")
    if policy is not None:
        p=policy[(policy.store_id==store)&(policy.dept_id==dept)].copy()
        if len(p):
            model=st.selectbox("Forecast model for policy comparison",sorted(p.model.unique()))
            q=p[p.model==model].sort_values("quantile")
            st.dataframe(q[["quantile","forecast_4w_units","safety_buffer_units","suggested_coverage_units","actual_4w_units","covered","underage_units","overage_units"]],use_container_width=True,hide_index=True)
            st.plotly_chart(px.line(q,x="quantile",y="suggested_coverage_units",markers=True,title="Coverage recommendation as safety quantile increases"),use_container_width=True)
            st.caption("Calibration uses rolling-origin four-week residual blocks; final holdout is kept separate. Small calibration samples limit coverage guarantees.")
        else:
            st.info("No policy results available for this department.")
    costs=load("inventory_cost_sensitivity.csv")
    if costs is not None:
        st.markdown("**Illustrative underage/overage cost sensitivity**")
        st.dataframe(costs[(costs.store_id==store)&(costs.dept_id==dept)],use_container_width=True,hide_index=True)
        st.caption("Cost ratios are scenarios, not actual Walmart cost data.")

with tab5:
    st.subheader("Methodology")
    st.markdown("""
- Two stores (CA_1 and TX_1 by default), all available departments, with a store selector.
- Daily M5 unit sales are aggregated to weekly department totals using the M5 calendar week key.
- Baselines: naive, four-week moving average and seasonal naive (52 weeks).
- Predictive models: Ridge and Random Forest.
- Backtesting: expanding training windows, recursive four-week forecasts, non-overlapping origins.
- Final evaluation: last four observed weeks, excluded from model selection and inventory-buffer calibration.
- Inventory buffer: empirical quantiles of positive cumulative four-week residuals from rolling backtests.
- Cost sensitivity: illustrative underage-to-overage ratios of 1:1, 2:1 and 5:1.
""")
    st.subheader("Limitations")
    st.markdown("""
- Weekly sales are not the same as latent customer demand when products are unavailable.
- No stock-on-hand, replenishment lead times, purchase orders, holding costs or stockout labels are provided.
- Cost ratios are hypothetical scenarios and must be labelled as assumptions.
- The analysis covers two stores; results should not be generalised to all Walmart stores without additional testing.
- Holiday/event comparisons are observational and can be confounded by seasonality and other factors.
""")
