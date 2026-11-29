
from pathlib import Path
import json, warnings, argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy import stats
from statsmodels.stats.multitest import multipletests
import joblib

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

STORE_IDS = ["CA_1", "TX_1"]  # Two stores from different states for comparison
HORIZON = 4            # four weekly periods
SEED = 42
N_BACKTEST_ORIGINS = 6
STEP = 4               # non-overlapping 4-week backtest windows

def load_calendar():
    p = RAW / "calendar.csv"
    if not p.exists(): raise FileNotFoundError(f"Missing {p}. Download and extract the M5 files into data/raw/.")
    cal = pd.read_csv(p)
    cal["date"] = pd.to_datetime(cal["date"])
    cal["event_flag"] = cal[["event_name_1","event_name_2"]].notna().any(axis=1).astype(int)
    cal["event_type_flag"] = cal[["event_type_1","event_type_2"]].notna().any(axis=1).astype(int)
    return cal

def load_weekly_department_data(store_ids=STORE_IDS):
    sales_path = RAW / "sales_train_evaluation.csv"
    if not sales_path.exists():
        raise FileNotFoundError(
            f"Missing {sales_path}. M5 data is not bundled because Kaggle requires accepting competition rules. "
            "See README.md for download instructions."
        )
    cal = load_calendar()
    sales = pd.read_csv(sales_path)
    required = {"store_id","dept_id","item_id"}
    if not required.issubset(sales.columns): raise ValueError(f"Sales file must contain {required}")
    missing_stores = sorted(set(store_ids) - set(sales.store_id.unique()))
    if missing_stores: raise ValueError(f"Unknown stores: {missing_stores}. Available stores: {sorted(sales.store_id.unique())}")
    s = sales[sales.store_id.isin(store_ids)].copy()
    if s.empty: raise ValueError(f"None of the requested stores found: {store_ids}")
    day_cols = [c for c in s.columns if c.startswith("d_")]
    day_cols = sorted(day_cols, key=lambda x:int(x[2:]))
    # Aggregate wide by department before melting: low memory footprint.
    dept_daily = s.groupby(["store_id", "dept_id"], sort=True)[day_cols].sum()
    # Map d_ columns to actual calendar rows, preserving the competition's day index.
    day_ids = pd.DataFrame({"d":day_cols})
    day_ids["d_num"] = day_ids.d.str[2:].astype(int)
    cal = cal.copy()
    cal["d_num"] = cal["d"].str[2:].astype(int)
    cal = cal.set_index("d_num").loc[day_ids.d_num].reset_index()
    rows=[]
    for (store_id, dept), vals in dept_daily.iterrows():
        tmp = pd.DataFrame({"d_num":day_ids.d_num.to_numpy(), "units":vals.to_numpy(dtype=float)})
        tmp = tmp.merge(cal[["d_num","date","wm_yr_wk","event_flag","event_type_flag","snap_CA","snap_TX","snap_WI"]], on="d_num", how="left")
        tmp["store_id"] = store_id
        tmp["dept_id"] = dept
        rows.append(tmp)
    daily = pd.concat(rows, ignore_index=True)
    daily["state"] = daily.store_id.str.split("_").str[0]
    daily["snap_flag"] = 0.0
    for state, snap_col in {"CA":"snap_CA","TX":"snap_TX","WI":"snap_WI"}.items():
        mask = daily.state.eq(state)
        daily.loc[mask, "snap_flag"] = daily.loc[mask, snap_col].fillna(0).astype(float)
    weekly = daily.groupby(["store_id","dept_id","wm_yr_wk"], as_index=False).agg(
        date=("date","min"), units=("units","sum"), days_in_week=("date","count"),
        event_days=("event_flag","sum"), event_type_days=("event_type_flag","sum"),
        snap_days=("snap_flag","sum")
    )
    weekly = weekly.sort_values(["store_id","dept_id","date"]).reset_index(drop=True)
    weekly["week_num"] = weekly.groupby(["store_id","dept_id"]).cumcount()
    # Add department-level average selling price (unweighted SKU mean) as descriptive context only.
    price_path = RAW / "sell_prices.csv"
    if price_path.exists():
        prices = pd.read_csv(price_path)
        p = prices[prices.store_id.isin(store_ids)].merge(
            s[["store_id","item_id","dept_id"]].drop_duplicates(), on=["store_id","item_id"], how="inner"
        )
        p = p.groupby(["store_id","dept_id","wm_yr_wk"],as_index=False).sell_price.mean().rename(columns={"sell_price":"mean_sku_price"})
        weekly = weekly.merge(p,on=["store_id","dept_id","wm_yr_wk"],how="left")
    weekly["year"] = weekly.date.dt.year
    weekly["month"] = weekly.date.dt.month
    weekly["quarter"] = weekly.date.dt.quarter
    weekly["week_of_year"] = weekly.date.dt.isocalendar().week.astype(int)
    weekly["trend"] = weekly.groupby(["store_id","dept_id"]).cumcount()
    return weekly, sales, cal

def make_feature_row(hist, future_row):
    y = hist["units"].to_numpy(dtype=float)
    f = {}
    for lag in [1,2,3,4,8,13,26,52]:
        f[f"lag_{lag}"] = y[-lag] if len(y)>=lag else np.nan
    for w in [4,8,13,26,52]:
        f[f"roll_mean_{w}"] = float(np.mean(y[-w:])) if len(y)>=min(w,4) else np.nan
        f[f"roll_std_{w}"] = float(np.std(y[-w:],ddof=1)) if len(y)>=min(w,4)+1 else np.nan
    f["month"] = int(future_row.month)
    f["quarter"] = int(future_row.quarter)
    f["week_of_year"] = int(future_row.week_of_year)
    f["trend"] = int(future_row.trend)
    f["event_days"] = float(future_row.event_days)
    f["event_type_days"] = float(future_row.event_type_days)
    f["snap_days"] = float(future_row.snap_days)
    f["days_in_week"] = float(future_row.days_in_week)
    return f

FEATURES = [f"lag_{x}" for x in [1,2,3,4,8,13,26,52]] + \
           [f"roll_mean_{x}" for x in [4,8,13,26,52]] + \
           [f"roll_std_{x}" for x in [4,8,13,26,52]] + \
           ["month","quarter","week_of_year","trend","event_days","event_type_days","snap_days","days_in_week"]

def supervised_frame(g):
    rows=[]
    g=g.sort_values("date").reset_index(drop=True)
    for i in range(52,len(g)):
        feat=make_feature_row(g.iloc[:i],g.iloc[i])
        feat["target"]=float(g.iloc[i].units)
        feat["date"]=g.iloc[i].date
        rows.append(feat)
    return pd.DataFrame(rows)

def make_model(name):
    if name=="Ridge":
        return make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=10.0))
    if name=="Random_Forest":
        return make_pipeline(SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=30,max_depth=8,min_samples_leaf=5,
                                  max_features=0.85,random_state=SEED,n_jobs=1))
    if name=="Hist_Gradient_Boosting":
        return make_pipeline(SimpleImputer(strategy="median"),
            HistGradientBoostingRegressor(max_iter=150,learning_rate=0.05,max_leaf_nodes=15,
                                          l2_regularization=2.0,random_state=SEED))
    raise ValueError(name)

def recursive_predict(g_hist, future_rows, model_name, fitted=None):
    hist=g_hist[["date","units","month","quarter","week_of_year","trend","event_days","event_type_days","snap_days","days_in_week"]].copy()
    preds=[]
    if model_name in ["Ridge","Random_Forest","Hist_Gradient_Boosting"] and fitted is None:
        sup=supervised_frame(g_hist)
        if len(sup)<30: raise ValueError("Not enough supervised history for model fitting.")
        fitted=make_model(model_name)
        fitted.fit(sup[FEATURES],sup.target)
    for _,r in future_rows.iterrows():
        if model_name=="Naive": pred=float(hist.units.iloc[-1])
        elif model_name=="Moving_Average_4": pred=float(hist.units.tail(4).mean())
        elif model_name=="Seasonal_Naive_52":
            pred=float(hist.units.iloc[-52]) if len(hist)>=52 else float(hist.units.tail(4).mean())
        else:
            x=pd.DataFrame([make_feature_row(hist,r)])[FEATURES]
            pred=float(fitted.predict(x)[0])
        pred=max(0.0,pred)
        preds.append(pred)
        add=r.copy(); add["units"]=pred
        hist=pd.concat([hist,pd.DataFrame([add])],ignore_index=True)
    return np.array(preds), fitted

def backtest_department(g, n_origins=N_BACKTEST_ORIGINS):
    g=g.sort_values("date").reset_index(drop=True)
    # Last 4 weeks are reserved for a final untouched test. Backtest origins end before them.
    final_test_start=len(g)-HORIZON
    first_origin=max(52+30, final_test_start - n_origins*STEP)
    origins=list(range(first_origin,final_test_start-HORIZON+1,STEP))
    rows=[]
    for fold,origin in enumerate(origins,1):
        hist=g.iloc[:origin].copy()
        fut=g.iloc[origin:origin+HORIZON].copy()
        if len(fut)!=HORIZON: continue
        for model_name in ["Naive","Moving_Average_4","Seasonal_Naive_52","Ridge","Random_Forest"]:
            try:
                pred, fitted=recursive_predict(hist,fut,model_name)
            except Exception as e:
                if model_name in ["Ridge","Random_Forest"]:
                    print(f"Skipping {model_name} dept {g.dept_id.iloc[0]} fold {fold}: {e}")
                    continue
                raise
            for j,(_,r) in enumerate(fut.iterrows()):
                rows.append({"dept_id":g.dept_id.iloc[0],"fold":fold,"origin_date":hist.date.iloc[-1],
                             "date":r.date,"horizon":j+1,"actual":float(r.units),
                             "prediction":float(pred[j]),"model":model_name,
                             "event_days":float(r.event_days)})
    return pd.DataFrame(rows)

def metric_rows(pred):
    out=[]
    for (store,dept,model),g in pred.groupby(["store_id","dept_id","model"]):
        e=g.actual-g.prediction
        scale=np.mean(np.abs(np.diff(g.sort_values("date").actual.to_numpy())))
        out.append({"store_id":store,"dept_id":dept,"model":model,"n":len(g),
                    "MAE":mean_absolute_error(g.actual,g.prediction),
                    "RMSE":mean_squared_error(g.actual,g.prediction)**0.5,
                    "WAPE_pct":100*np.abs(e).sum()/max(np.abs(g.actual).sum(),1e-9),
                    "Bias_actual_minus_pred":e.mean(),
                    "MASE_approx":np.abs(e).mean()/max(scale,1e-9)})
    return pd.DataFrame(out)

def final_holdout(g):
    g=g.sort_values("date").reset_index(drop=True)
    hist=g.iloc[:-HORIZON].copy()
    fut=g.iloc[-HORIZON:].copy()
    rows=[]
    for model_name in ["Naive","Moving_Average_4","Seasonal_Naive_52","Ridge","Random_Forest"]:
        try:
            pred,_=recursive_predict(hist,fut,model_name)
        except Exception as e:
            print(f"Final holdout skipped {model_name} dept {g.dept_id.iloc[0]}: {e}")
            continue
        for j,(_,r) in enumerate(fut.iterrows()):
            rows.append({"dept_id":g.dept_id.iloc[0],"date":r.date,"horizon":j+1,
                         "actual":float(r.units),"prediction":float(pred[j]),"model":model_name})
    return pd.DataFrame(rows)

def inventory_policy(backtest, final_preds):
    # Calibrate four-week residual allowance using rolling-origin backtest blocks.
    # Use empirical quantiles of positive 4-week cumulative residuals.
    rows=[]
    for (store,dept),g in backtest.groupby(["store_id","dept_id"]):
        for model,mg in g.groupby("model"):
            block=mg.groupby("fold").agg(actual=("actual","sum"),pred=("prediction","sum")).reset_index()
            residual=(block.actual-block.pred).to_numpy()
            if len(residual)<6: continue
            final=final_preds[(final_preds.store_id==store)&(final_preds.dept_id==dept)&(final_preds.model==model)]
            if len(final)!=HORIZON: continue
            fsum=float(final.prediction.sum()); actual=float(final.actual.sum())
            for q in [0.50,0.75,0.90]:
                buffer=max(0.0,float(np.quantile(residual,q,method="higher")))
                cover=fsum+buffer
                rows.append({"store_id":store,"dept_id":dept,"model":model,"quantile":q,"calibration_blocks":len(residual),
                             "forecast_4w_units":fsum,"safety_buffer_units":buffer,
                             "suggested_coverage_units":cover,"actual_4w_units":actual,
                             "covered":bool(actual<=cover),"overage_units":max(0.0,cover-actual),
                             "underage_units":max(0.0,actual-cover)})
    out=pd.DataFrame(rows)
    if len(out):
        # Scenario-based newsvendor-style cost comparison; costs are assumptions, not learned data.
        cost_rows=[]
        for _,r in out.iterrows():
            for ratio in [1,2,5]: # underage cost / overage cost
                c_under=float(ratio); c_over=1.0
                cost=c_under*r.underage_units+c_over*r.overage_units
                cost_rows.append({"store_id":r.store_id,"dept_id":r.dept_id,"model":r.model,"quantile":r.quantile,
                                  "underage_to_overage_cost_ratio":ratio,"realized_proxy_cost":cost,
                                  "assumption":"Illustrative cost ratio; no actual Walmart inventory costs available."})
        pd.DataFrame(cost_rows).to_csv(OUT/"inventory_cost_sensitivity.csv",index=False)
    out.to_csv(OUT/"inventory_policy_test.csv",index=False)
    return out

def holiday_analysis(weekly):
    rows=[]
    for (store,dept),g in weekly.groupby(["store_id","dept_id"]):
        # Weekly event exposure vs no-event weeks. Small event counts are explicitly shown.
        a=g[g.event_days>0].units.to_numpy()
        b=g[g.event_days==0].units.to_numpy()
        if len(a)>0 and len(b)>0:
            u,p=stats.mannwhitneyu(a,b,alternative="two-sided")
            rows.append({"store_id":store,"dept_id":dept,"event_weeks":len(a),"non_event_weeks":len(b),
                         "event_median_units":np.median(a),"non_event_median_units":np.median(b),
                         "median_difference":np.median(a)-np.median(b),"mannwhitney_p":p})
    out=pd.DataFrame(rows)
    if len(out): out["BH_adjusted_p"]=multipletests(out.mannwhitney_p,method="fdr_bh")[1]
    out.to_csv(OUT/"holiday_analysis.csv",index=False)

def data_quality_report(store_ids):
    """Create transparent checks without treating genuine zero sales as errors."""
    sales_path = RAW / "sales_train_evaluation.csv"
    sales = pd.read_csv(sales_path)
    cal = load_calendar()
    prices_path = RAW / "sell_prices.csv"
    prices = pd.read_csv(prices_path) if prices_path.exists() else None
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    selected = sales[sales.store_id.isin(store_ids)].copy()
    checks = {
        "requested_stores": store_ids,
        "available_stores": sorted(sales.store_id.unique().tolist()),
        "selected_item_store_rows": int(len(selected)),
        "selected_stores_found": sorted(selected.store_id.unique().tolist()),
        "duplicate_item_store_keys": int(selected.duplicated(["item_id","store_id"]).sum()),
        "missing_values_in_sales_matrix": int(selected[day_cols].isna().sum().sum()),
        "negative_sales_values": int((selected[day_cols] < 0).sum().sum()),
        "zero_sales_cells": int((selected[day_cols] == 0).sum().sum()),
        "sales_day_columns": int(len(day_cols)),
        "calendar_rows": int(len(cal)),
        "calendar_duplicate_day_ids": int(cal.d.duplicated().sum()),
        "calendar_missing_dates": int(cal.date.isna().sum()),
        "calendar_duplicate_dates": int(cal.date.duplicated().sum()),
        "calendar_day_alignment": bool(set(day_cols).issubset(set(cal.d))),
        "extra_calendar_days_after_sales_history": int(len(cal) - len(day_cols)),
        "price_rows_for_selected_stores": int(prices[prices.store_id.isin(store_ids)].shape[0]) if prices is not None else None,
        "price_missing_values": int(prices[prices.store_id.isin(store_ids)].sell_price.isna().sum()) if prices is not None else None,
        "negative_prices": int((prices[prices.store_id.isin(store_ids)].sell_price < 0).sum()) if prices is not None else None,
        "price_duplicate_keys": int(prices[prices.store_id.isin(store_ids)].duplicated(["store_id","item_id","wm_yr_wk"]).sum()) if prices is not None else None,
        "note": "Zero sales are retained as valid observations; they are not automatically data errors. Missing sell-price rows can reflect item-week availability and are not imputed into the sales target."
    }
    (OUT / "data_quality_report.json").write_text(json.dumps(checks, indent=2))
    return checks

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stores", nargs="+", default=STORE_IDS, help="One or more M5 store IDs, e.g. --stores CA_1 TX_1")
    args=parser.parse_args()
    stores = args.stores
    print("Running data-quality checks...")
    quality = data_quality_report(stores)
    if quality["duplicate_item_store_keys"] or quality["missing_values_in_sales_matrix"] or quality["negative_sales_values"] or not quality["calendar_day_alignment"]:
        raise ValueError("Critical data-quality validation failed. Inspect outputs/data_quality_report.json")
    weekly, sales, cal=load_weekly_department_data(stores)
    weekly.to_csv(OUT/"weekly_department_sales.csv",index=False)
    print(f"Stores {', '.join(stores)}: {weekly.groupby(['store_id','dept_id']).ngroups} store-departments; {weekly.dept_id.nunique()} unique departments.")
    all_bt=[]; all_final=[]
    for (store,dept),g in weekly.groupby(["store_id","dept_id"]):
        print(f"Backtesting {store} / {dept}...")
        bt=backtest_department(g); bt["store_id"] = store; all_bt.append(bt)
        fh=final_holdout(g); fh["store_id"] = store; all_final.append(fh)
    backtest=pd.concat(all_bt,ignore_index=True)
    final=pd.concat(all_final,ignore_index=True)
    backtest.to_csv(OUT/"rolling_backtest_predictions.csv",index=False)
    final.to_csv(OUT/"final_holdout_predictions.csv",index=False)
    metrics=metric_rows(backtest)
    metrics.to_csv(OUT/"rolling_backtest_metrics.csv",index=False)
    inventory_policy(backtest,final)
    holiday_analysis(weekly)
    imp=[]
    for (store,dept),g in weekly.groupby(["store_id","dept_id"]):
        hist=g.iloc[:-HORIZON]; sup=supervised_frame(hist)
        if len(sup)<30: continue
        model=make_model("Random_Forest"); model.fit(sup[FEATURES],sup.target)
        rf=model.named_steps["randomforestregressor"]
        imp.extend([{"store_id":store,"dept_id":dept,"feature":f,"importance":v} for f,v in zip(FEATURES,rf.feature_importances_)])
    pd.DataFrame(imp).to_csv(OUT/"feature_importance.csv",index=False)
    desc=weekly.groupby(["store_id","dept_id"]).units.agg(["count","mean","median","std","min","max"]).reset_index()
    desc["coefficient_of_variation"]=desc["std"]/desc["mean"].replace(0,np.nan)
    desc.to_csv(OUT/"department_descriptive_stats.csv",index=False)
    metadata={"stores":stores,"scope":"two_stores_all_departments","departments":sorted(weekly.dept_id.unique().tolist()),
      "date_start":str(weekly.date.min().date()),"date_end":str(weekly.date.max().date()),
      "weekly_rows_per_store_department":{f"{k[0]}|{k[1]}":int(v) for k,v in weekly.groupby(["store_id","dept_id"]).size().items()},
      "forecast_horizon_weeks":HORIZON,"backtest_origins_target":N_BACKTEST_ORIGINS,
      "random_forest_trees":30,
      "backtest_stride_weeks":STEP,"final_holdout_weeks":HORIZON,
      "target":"weekly unit sales aggregated by department and store",
      "inventory_policy":"empirical quantiles of positive 4-week cumulative forecast residuals; cost sensitivity uses explicit assumed underage/overage ratios",
      "caveats":["sales are a proxy for demand; stockout availability is not observed","inventory cost ratios are scenarios, not actual Walmart costs","weekly aggregation uses M5 wm_yr_wk; partial edge weeks may occur","two stores are analysed; findings are not automatically generalisable to all M5 stores"]}
    (OUT/"run_metadata.json").write_text(json.dumps(metadata,indent=2))
    print("\nRolling backtest metrics:")
    print(metrics.sort_values(["store_id","dept_id","MAE"]).to_string(index=False))
    print("\nStockSense M5 two-store build complete.")

if __name__=="__main__": main()
