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

## Battery dispatch
A 1 MW / 2 MWh battery is scheduled for each day with the forecast prices and paid at the actual prices. A mixed-integer optimization finds the best schedule.

| Schedule based on | Revenue per day, Oct-Dec 2025 | Share of perfect foresight | With weekly retraining, Apr-Dec 2025 |
|---|---|---|---|
| Perfect foresight (upper limit) | 170 € | 100% | 259 € (100%) |
| **XGBoost** | **158 €** | **93%** | **249 € (96%)** |
| Linear regression | 145 € | 85% | 243 € (94%) |
| Baseline: same hour yesterday | 134 € | 79% | 227 € (88%) |

![Battery dispatch](batterie_vergleich.png)

**Assumptions:** 90% round-trip efficiency, empty at the start and end of each day, day-ahead market only, no influence on the price. Battery wear (about 1.8 cycles per day), grid fees and trading fees are not included, so this is gross revenue, not profit. The limitation on forecast timing above applies here too.

## Roadmap
- [x] Load data, baseline forecast
- [x] Features: hour, weekday, wind and solar forecast, load
- [x] ML models and comparison
- [x] Battery dispatch strategy based on the forecast

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook 01_daten.ipynb # load data + baseline
python plot_preise.py           # recreate price_2025.png
python daten.py                 # download prices and load/wind/solar forecasts (CSVs are included)
python modell.py                # evaluation, writes ergebnisse*.csv and prognose_vergleich.png
python batterie.py              # battery dispatch (run modell.py first)
python prognose.py              # forecast tomorrow's 24 hourly prices
python -m pytest                # tests, incl. check against look-ahead leakage
```

## Tech
Python, pandas, scikit-learn, XGBoost, matplotlib, Jupyter

## Author
Kevin Wahl, MSc Sustainable Electrical Energy Supply, University of Stuttgart
