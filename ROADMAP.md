# Roadmap

Small steps, each about 1-3 hours and one pull request. Every model is scored
the same way, so the results table in the README stays a fair comparison.

## Evaluation rule (applies to every step)
- **Time-based split:** train on data up to September 2025 (originally January-September 2025), test on October-December 2025.
  Never shuffle: a model must not learn from the future it is supposed to predict.
- **Metric:** mean absolute error (MAE) in €/MWh on the test period.
- **Benchmark:** the naive forecast "price 24h earlier", scored on the same test period.
  A model is only useful if it beats this baseline.

## Steps

| # | Step | What and why | Status |
|---|---|---|---|
| 1 | Calendar features | Hour, weekday, month, weekend, German public holidays (in local time). Demand follows daily and weekly routines, and prices follow demand. | ✅ `features.py` |
| 2 | Wind and solar forecasts | Day-ahead forecasts of wind and solar generation for DE-LU (Energy-Charts or ENTSO-E Transparency Platform). Renewables push prices down and cause negative prices. Use *forecasts*, not actual generation: at auction time (noon the day before) the actuals are unknown. | ✅ `daten.py` |
| 3 | Load forecast | Day-ahead load forecast (ENTSO-E). Residual load = load - wind - solar is the main price driver in merit-order logic. | ✅ `daten.py` |
| 4 | Train/test split + baseline | Build the feature table, apply the split above, recompute the 24h baseline on the test period only. | ✅ `modell.py` |
| 5 | Linear regression | First ML model (scikit-learn). Easy to interpret: the coefficients show how much each feature moves the price. | ✅ `modell.py` |
| 6 | XGBoost | Gradient-boosted trees capture non-linear effects (e.g. prices drop sharply only when solar is very high). Compare MAE and feature importance with step 5. | ✅ `modell.py` |
| 7 | Battery dispatch strategy | Use the forecast to schedule a simple battery (e.g. 1 MW / 2 MWh): charge in the cheapest hours, discharge in the most expensive. Compare revenue with perfect foresight and with the baseline forecast. | ✅ `batterie.py` |
| 8 | Polish | Clean notebooks, final charts, README summary of results and lessons learned. | ✅ |

## Possible extras (only if time allows)
- ✅ More training data (since 2016), with recent years weighted more
- ✅ Course of the residual load, price at similar residual load, prices of neighbouring countries
- ✅ SMARD as backup source, average of XGBoost and linear regression as main model
- ✅ Holidays, Austria, forecast errors, expansion, power plants: built in (`indikatoren.py`), no gain, off by default
- ✅ Features that follow a fast change of the price level, XGBoost on relative prices in the mix
- ✅ Oil, monthly gas and CO2 prices: tested, no gain, not built in
- ✅ Separate model for price spikes, weighted by the estimated risk: practically neutral, part of the mix
- ✅ Temperature in France: tested, no gain, not built in
- ✅ Daily log of real forecasts (`protokoll.py`)
- ✅ Swiss price for the delivery day (auction one hour earlier): 2026 error from 40% to 34% of the baseline
- ✅ GFS weather forecast from before the auction: tested, higher error than with the official forecasts (2026: 36% instead of 34% of the baseline), not used in normal operation
- ✅ GFS as a stand-in on days when the official wind and solar forecasts are missing (`gfs.py`)
- ✅ SMARD also fills single gaps of Energy-Charts
- ✅ Correction for forecasts that are too low several days in a row: tested, no gain, not built in
- Goal: error below 35% of the baseline (reached on 2026 in the backtest, 35% on October-December 2025)
- Daily gas prices with a long history, plant outages
