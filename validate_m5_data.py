from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent
RAW=ROOT/"data"/"raw"
required={"calendar.csv":["d","date","wm_yr_wk"],"sales_train_evaluation.csv":["store_id","dept_id","item_id"],"sell_prices.csv":["store_id","item_id","wm_yr_wk","sell_price"]}
for file,cols in required.items():
    p=RAW/file
    if not p.exists(): raise SystemExit(f"Missing {p}. See README.md.")
    df=pd.read_csv(p,nrows=5)
    missing=[c for c in cols if c not in df.columns]
    if missing: raise SystemExit(f"{file} is missing required columns: {missing}")
    print(f"OK: {file} (required columns present)")
sales_header=pd.read_csv(RAW/"sales_train_evaluation.csv",nrows=0).columns
day_cols=[c for c in sales_header if c.startswith("d_")]
cal=pd.read_csv(RAW/"calendar.csv",usecols=["d"])
print(f"Found {len(day_cols)} daily sales columns and {len(cal)} calendar rows.")
if len(day_cols)<1800: raise SystemExit("Expected full M5 evaluation history; fewer than 1,800 daily columns found.")
if not set(day_cols).issubset(set(cal.d)): raise SystemExit("Calendar does not cover every sales day column.")
print("M5 input files pass structural validation.")
