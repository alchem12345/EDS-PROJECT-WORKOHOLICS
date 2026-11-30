# StockSense — M5 Two-Store Edition

**An explainable retail demand forecasting and uncertainty-aware inventory planning system.**

This version analyses **CA_1 and TX_1** (two stores from different states) across all available departments. It uses the M5 daily unit-sales data, aggregates it into retail weeks, compares forecasting baselines and machine-learning models, and evaluates calibrated four-week stock-coverage buffers.

## Here is the video explanation of the project 
https://www.youtube.com/watch?v=uZuIEl57f3Q


## 1. Dataset status and placement

The project expects these three files in `data/raw/`:

```text
StockSense_M5/
  data/raw/
    calendar.csv
    sales_train_evaluation.csv
    sell_prices.csv
```

`sample_submission.csv` and `sales_train_validation.csv` are not required. Use `sales_train_evaluation.csv` for the full 1,941-day labelled history. The calendar contains additional future dates beyond the labelled sales period; this is expected.

If you already received the complete StockSense ZIP containing `data/raw/`, **you do not need to copy or move the dataset again**. Otherwise, download the files from the official M5 competition page after accepting its rules: https://www.kaggle.com/competitions/m5-forecasting-accuracy/data

## 2. Data quality checks

Run `python validate_m5_data.py` for structural validation, then `python build_stocksense_m5.py` to run the deeper checks and analysis. The pipeline creates `outputs/data_quality_report.json`, checking:

- Duplicate item-store keys.
- Missing and negative values in the selected stores' daily sales matrix.
- Zero-sales cells (reported, not removed: zero can be a genuine observation).
- Calendar day-ID coverage, duplicate day IDs and duplicate dates.
- Missing/negative selling prices and duplicate store-item-week price keys.

M5 is structured and has no missing or negative values in the selected sales matrix in the current data check. It contains many zero-sales cells; these are retained. The calendar has more rows than the sales matrix because it includes extra dates; the relevant check is that every sales day ID is covered, not that both files have equal row counts. Missing price *rows* can occur for item-week combinations and are not equivalent to missing numeric price values.

## 3. Install and run (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python validate_m5_data.py
python build_stocksense_m5.py
streamlit run app.py
```

No source-code edits are needed for the default two-store run. The defaults are CA_1 and TX_1. To select different stores, use for example:

```powershell
python build_stocksense_m5.py --stores CA_1 TX_1
```

The dashboard has a store selector and a department selector.

## 4. Methodology

- Aggregate daily unit sales by store and department into M5 `wm_yr_wk` periods.
- Retain days-in-week, event exposure and state-specific SNAP exposure.
- Descriptive statistics and event-week comparisons (Mann–Whitney with Benjamini–Hochberg adjustment).
- Forecast baselines: naive, four-week moving average and 52-week seasonal naive.
- Models: Ridge regression and Random Forest.
- Features: sales lags, rolling means/standard deviations, calendar, event and SNAP variables.
- Recursive four-week forecasts with expanding-window rolling-origin backtesting with 6 four-week-spaced origins.
- Metrics: MAE, RMSE, WAPE, bias and approximate MASE.
- Last four observed weeks are held out for a final diagnostic and excluded from buffer calibration.
- Inventory buffer quantiles (50th, 75th, 90th) are estimated from cumulative four-week residuals on rolling backtest blocks.
- Illustrative underage:overage cost ratios (1:1, 2:1, 5:1) are sensitivity scenarios, not observed Walmart costs.

## 5. Outputs

The pipeline writes weekly department data, data-quality report, descriptive statistics, holiday analysis, rolling backtest predictions and metrics, final holdout predictions, inventory policy results, cost sensitivity, feature importance and run metadata to `outputs/`.

## 6. Important limitations

- M5 contains units sold, not true latent demand. Stockouts and unavailable-product demand are not observed.
- The dataset has no on-hand inventory, supplier lead times, purchase orders, replenishment costs or holding costs. Stock coverage is therefore an indicative planning proxy, not an exact purchase order.
- Two stores improve comparison but do not establish generalisability to all ten M5 stores.
- The four-week final holdout is one short evaluation window. Report it alongside rolling-origin results.
- Empirical upper residual quantiles are based on a limited number of backtest blocks; do not claim guaranteed 90% service levels.
- Event associations are not causal effects.

## Source

Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2020). *The M5 accuracy competition: Results, findings, and conclusions*. International Journal of Forecasting. Dataset: M5 Forecasting – Accuracy, Kaggle; use is subject to competition rules.
