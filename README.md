# Day-Ahead Electricity Price Forecast (DE-LU)

Forecasting hourly day-ahead electricity prices for the German-Luxembourg bidding zone with Python and machine learning.

## Why
Prices swing from below -200 €/MWh on sunny spring days to over 500 €/MWh during dark, windless periods. Good forecasts matter for trading, battery storage and grid operation.

## Data
- Day-ahead prices 2025 from the [Energy-Charts API](https://api.energy-charts.info/) (Fraunhofer ISE)
- Day-ahead forecasts of load, onshore/offshore wind and solar for Germany from the same API
- Resampled to hourly values (timestamps in UTC; quarter-hourly prices from Oct 2025 are averaged)

![Price 2025](price_2025.png)

## Results
**Main evaluation:** trained on January-September 2025, tested on October-December 2025 (never shuffled).

| Model | MAE (€/MWh) | RMSE (€/MWh) | MAE vs. baseline |
|---|---|---|---|
| Baseline: same hour yesterday | 25.7 | 40.2 | |
| Linear regression (ridge, one model per hour) | 18.5 | 25.9 | -28% |
| **XGBoost** | **16.1** | **24.0** | **-37%** |

**With weekly retraining** (as in real operation), tested on April-December 2025:

| Model | MAE (€/MWh) | RMSE (€/MWh) | MAE vs. baseline |
|---|---|---|---|
| Baseline: same hour yesterday | 24.8 | 38.6 | |
| Linear regression | 14.5 | 21.8 | -42% |
| **XGBoost** | **11.8** | **20.0** | **-52%** |

Residual load (load minus wind and solar) is by far the most important feature. Without the load, wind and solar forecasts, XGBoost only reaches 19.6 €/MWh in the main evaluation.

![Backtest](prognose_vergleich.png)

## Model
- **Prices:** same hour 1, 2, 3 and 7 days ago; yesterday's mean, min, max and last hour; 7-day mean
- **Calendar:** hour, weekday, public holidays, season (German local time, including clock changes)
- **Day-ahead forecasts:** load, wind, solar and the resulting residual load

**Limitation:** the official wind and solar forecasts are usually published on the evening before delivery, after the 12:00 auction. The results therefore show how well prices can be explained with day-ahead information; bidding before the auction would need an earlier weather forecast.

## Roadmap
- [x] Load data, baseline forecast
- [x] Features: hour, weekday, wind and solar forecast, load
- [x] ML models and comparison
- [ ] Battery dispatch strategy based on the forecast

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook 01_daten.ipynb # load data + baseline
python plot_preise.py           # recreate price_2025.png
python daten.py                 # download prices and load/wind/solar forecasts (CSVs are included)
python modell.py                # evaluation, writes ergebnisse.csv and prognose_vergleich.png
python prognose.py              # forecast tomorrow's 24 hourly prices
python -m pytest test_modell.py # tests, incl. check against look-ahead leakage
```

## Tech
Python, pandas, scikit-learn, XGBoost, matplotlib, Jupyter

## Author
Kevin Wahl, MSc Sustainable Electrical Energy Supply, University of Stuttgart
