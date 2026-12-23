# Day-Ahead Electricity Price Forecast (DE-LU)

Forecasting hourly day-ahead electricity prices for the German-Luxembourg bidding zone with Python and machine learning.

**Status (December 2026):** data, baseline and calendar features are done. Wind, solar and load features come next, followed by the first models.

![Hourly and daily average day-ahead price in 2025](price_2025.png)

## Why this matters
Every day at noon, the day-ahead auction sets the electricity price for each delivery period of the next day. In 2025, hourly prices in DE-LU ranged from -250 €/MWh (11 May, around midday) to 583 €/MWh (20 January, early evening), and 576 hours had a negative price.

A good forecast of these prices helps to:
- **trade:** decide how much to buy or sell, and at what price
- **run storage:** charge a battery in cheap hours and discharge it in expensive ones
- **shift demand:** move flexible consumption, such as industrial loads or EV charging, to cheaper hours

## Approach
1. **Baseline:** predict that each hour costs the same as 24 hours earlier. A model is only useful if it beats this.
2. **Features:** add what drives the price. Calendar features are done; day-ahead forecasts of wind, solar and load are planned.
3. **Models (planned):** linear regression first because it is easy to interpret, then XGBoost to capture non-linear effects.
4. **Application (planned):** use the forecast to schedule a battery and compare its revenue with perfect foresight.

**Evaluation:** models will be trained on January-September 2025 and tested on October-December 2025. The data is never shuffled, because a model must not learn from the future it is supposed to predict.

## Results
| Model | MAE (€/MWh) | Evaluated on |
|---|---|---|
| Baseline: price 24 hours earlier | 25.9 | full year 2025 |
| Linear regression | planned | Oct-Dec 2025 |
| XGBoost | planned | Oct-Dec 2025 |

MAE is the mean absolute error, i.e. how far the forecast is off on average. The baseline will be recalculated on October-December 2025, so that all models are compared on the same period.

## First insight: prices follow the weekly routine
![Average price by hour of day, workdays vs. weekends and holidays](price_profile.png)

On workdays, prices peak in the morning and in the evening. On weekends and public holidays the morning peak disappears, and the midday low falls to about 21 €/MWh, compared with 57 €/MWh on workdays. The likely reason: demand is lower on these days, while solar generation is the same.

`features.py` therefore adds hour, weekday, month, weekend and nationwide public holidays, all in local time (Europe/Berlin).

## Data
- **Source:** [Energy-Charts API](https://api.energy-charts.info/) (Fraunhofer ISE). Price data: Bundesnetzagentur | SMARD.de, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **File:** `preise_2025.csv` with 8,760 hourly values. `zeit` is the start of the hour in UTC, `preis` is the price in €/MWh.
- **Processing:** the auction switched from hourly to 15-minute prices for delivery from 1 October 2025. These are averaged to hourly values.

## Roadmap
- [x] Load data, baseline forecast
- [x] Calendar features
- [ ] Wind, solar and load forecasts as features
- [ ] Linear regression and XGBoost with a time-based train/test split
- [ ] Battery dispatch strategy based on the forecast

Details for each step: [ROADMAP.md](ROADMAP.md)

## How to run
```bash
git clone https://github.com/kevinwahl/strompreis-prognose.git
cd strompreis-prognose
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

python plot_preise.py             # recreate price_2025.png
python features.py                # build calendar features, recreate price_profile.png
jupyter notebook 01_daten.ipynb   # optional: download the data again, compute the baseline
```
The price data is included in the repository, so both scripts work without a download.

## Project structure
| File | Content |
|---|---|
| `01_daten.ipynb` | Downloads the prices, computes the baseline, saves the CSV |
| `preise_2025.csv` | Hourly day-ahead prices for 2025 |
| `features.py` | Calendar features and the price profile chart |
| `plot_preise.py` | Price chart for 2025 |
| `ROADMAP.md` | Planned steps and evaluation rules |

## Tech
Python, pandas, matplotlib, Jupyter. Planned: scikit-learn, XGBoost.

## Author
Kevin Wahl, MSc student in Sustainable Electrical Energy Supply, University of Stuttgart
