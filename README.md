# Day-Ahead Electricity Price Forecast (DE-LU)

Forecasting hourly day-ahead electricity prices for the German-Luxembourg bidding zone with Python and machine learning.

## Why
Prices swing from below -200 €/MWh on sunny spring days to over 500 €/MWh during dark, windless periods. Good forecasts matter for trading, battery storage and grid operation.

## Data
- Day-ahead prices 2025 from the [Energy-Charts API](https://api.energy-charts.info/) (Fraunhofer ISE)
- Resampled to hourly values (timestamps in UTC; quarter-hourly prices from Oct 2025 are averaged)

![Price 2025](price_2025.png)

## Features
Calendar features in local time (Europe/Berlin): hour, weekday, month, weekend and German public holidays (`features.py`).
On workdays the price shows a morning and an evening peak; on weekends and holidays the morning peak disappears and the midday dip (solar) is much deeper.

![Average price by hour](price_profile.png)

## Results
| Model | MAE (€/MWh) |
|---|---|
| Baseline: price 24h earlier | 25.9 |
| Linear regression | coming soon |
| XGBoost | coming soon |

## Roadmap
- [x] Load data, baseline forecast
- [x] Calendar features: hour, weekday, month, weekend, holidays
- [ ] Features: wind and solar forecast, load
- [ ] ML models (linear regression, XGBoost) with a time-based train/test split
- [ ] Battery dispatch strategy based on the forecast

Details and evaluation rules: [ROADMAP.md](ROADMAP.md)

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook 01_daten.ipynb # load data + baseline
python plot_preise.py           # recreate price_2025.png
python features.py              # calendar features + price_profile.png
```

## Tech
Python, pandas, scikit-learn, matplotlib, Jupyter

## Author
Kevin Wahl, MSc Sustainable Electrical Energy Supply, University of Stuttgart
