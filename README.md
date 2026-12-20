# Day-Ahead Electricity Price Forecast (DE-LU)

Forecasting hourly day-ahead electricity prices for the German-Luxembourg bidding zone with Python and machine learning.

## Why
Prices swing from below -200 €/MWh on sunny spring days to over 500 €/MWh during dark, windless periods. Good forecasts matter for trading, battery storage and grid operation.

## Data
- Day-ahead prices 2025 from the [Energy-Charts API](https://api.energy-charts.info/) (Fraunhofer ISE)
- Resampled to hourly values (timestamps in UTC; quarter-hourly prices from Oct 2025 are averaged)

![Price 2025](price_2025.png)

## Results
| Model | MAE (€/MWh) |
|---|---|
| Baseline: price 24h earlier | 25.9 |
| Linear regression | coming soon |
| XGBoost | coming soon |

## Roadmap
- [x] Load data, baseline forecast
- [ ] Features: hour, weekday, wind and solar forecast, load
- [ ] ML models and comparison
- [ ] Battery dispatch strategy based on the forecast

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook 01_daten.ipynb # load data + baseline
python plot_preise.py           # recreate price_2025.png
```

## Tech
Python, pandas, scikit-learn, matplotlib, Jupyter

## Author
Kevin Wahl, MSc Sustainable Electrical Energy Supply, University of Stuttgart
