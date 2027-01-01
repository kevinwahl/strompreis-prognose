# Day-Ahead Electricity Price Forecast (DE-LU)

Forecasting hourly day-ahead electricity prices for the German-Luxembourg bidding zone with Python and machine learning.

**Status (December 2026):** forecast models and battery dispatch are done. The main model averages two XGBoost models and linear regression, trained on up to 10 years of data. It cuts the baseline error by 63% on October-December 2025 and by 60% on 2026. A battery scheduled with it earns 93-97% of the maximum possible revenue.

![Hourly and daily average day-ahead price in 2025](price_2025.png)

## Why this matters
Every day at noon, the day-ahead auction sets the electricity price for each delivery period of the next day. In 2025, hourly prices in DE-LU ranged from -250 €/MWh (11 May, around midday) to 583 €/MWh (20 January, early evening), and 576 hours had a negative price.

A good forecast of these prices helps to:
- **trade:** decide how much to buy or sell, and at what price
- **run storage:** charge a battery in cheap hours and discharge it in expensive ones
- **shift demand:** move flexible consumption, such as industrial loads or EV charging, to cheaper hours

## Approach
1. **Baseline:** predict that each hour costs the same as 24 hours earlier. A model is only useful if it beats this.
2. **Features:** add what drives the price. These are past prices, the calendar, and day-ahead forecasts of wind, solar and load.
3. **Models:** linear regression first because it is easy to interpret, then XGBoost to capture non-linear effects. The final forecast is the average of two XGBoost variants and linear regression (mix).
4. **Application:** use the forecast to schedule a battery and compare its revenue with perfect foresight.

**Evaluation:** models are trained on data up to September 2025 and tested on October-December 2025. A second test covers 2026, with retraining every 4 weeks. The data is never shuffled, because a model must not learn from the future it is supposed to predict.

## Results
**Test 1:** trained on data up to September 2025, tested on October-December 2025.

| Model | MAE (€/MWh) | RMSE (€/MWh) | MAE vs. baseline |
|---|---|---|---|
| Baseline: same hour yesterday | 25.7 | 40.2 | |
| Linear regression (ridge, one model per hour) | 11.3 | 18.4 | -56% |
| XGBoost, only 1 year of data | 11.8 | 23.4 | -54% |
| XGBoost, 10 years | 9.1 | 15.3 | -65% |
| XGBoost on relative prices, 10 years | 9.8 | 19.4 | -62% |
| **Mix of the last two and linear regression** | **9.5** | **16.4** | **-63%** |

**Test 2:** 1 January to 23 December 2026, retrained every 4 weeks (as in real operation).

| Model | MAE (€/MWh) | RMSE (€/MWh) | MAE vs. baseline |
|---|---|---|---|
| Baseline: same hour yesterday | 35.5 | 58.5 | |
| Linear regression | 15.2 | 29.1 | -57% |
| XGBoost, only 1 year of data | 16.1 | 31.6 | -55% |
| XGBoost, 10 years | 14.8 | 29.2 | -58% |
| XGBoost on relative prices, 10 years | 14.7 | 29.5 | -59% |
| **Mix of the last two and linear regression** | **14.0** | **27.8** | **-60%** |

2026 was harder to predict: prices were higher (132 €/MWh on average, 89 in 2025) and more volatile. In that year, all three models of the mix are about equally good, and their average is better than each of them.

![Backtest](prognose_vergleich.png)

MAE is the mean absolute error, i.e. how far the forecast is off on average.

## Model
The main model is the plain average of three models: XGBoost, XGBoost on relative prices, and linear regression. The relative variant predicts how far a price is from the current price level, in units of the recent price spread. Trees cannot predict price levels they have never seen, so this helps when the level changes. On October 2023 to September 2025 the mix has an error of 10.5 €/MWh (XGBoost alone 10.9). It does not win everywhere: on October-December 2025, XGBoost alone is better.

- **Prices:** same hour 1, 2, 3 and 7 days ago; yesterday's mean, min, max and last hour; 7-day mean
- **Calendar:** hour, weekday, public holidays, season (German local time, including clock changes)
- **Day-ahead forecasts:** load, wind, solar and the resulting residual load
- **Course of the residual load:** change from yesterday, the hours before and after, daily maximum and minimum
- **Price at similar residual load:** average price of the 40 hours with the most similar residual load in the previous 28 days. It carries the current price level, including fuel costs.
- **Fast price level:** the same idea, but the weight halves every 2 or 5 days, and one version prefers days of the same type (workday or day off). Plus: how far the last 1, 3 and 7 days were from the 28-day expectation.
- **Neighbouring markets:** yesterday's prices in France, southern Norway (NO2) and Switzerland

All groups were chosen because they lowered the error on October 2023 to September 2025.

**Why the fast price level was added:** on 26 December 2026 the previous mix was off by 30.6 €/MWh. Prices had fallen quickly since mid-December (gas at the TTF hub fell from about 85 to 64 €/MWh during the month), but the 28-day average still expected the old level. With the new features and the relative model, the error on that day is 21.8 €/MWh. That day prompted the search, so it is not an independent test. On the validation period the error fell from 11.5 to 10.5 €/MWh, and on 24 December to 1 January from 10.9 to 9.4 (2023) and from 9.3 to 8.9 (2024).

**Training data:** up to 10 years before the forecast day. Price levels changed a lot (30 €/MWh on average in 2020, 235 in 2022), so recent data counts more: the weight halves with every year of age. History length and weighting were chosen on October 2024 to September 2025, before both tests.

**Limitation:** the official wind and solar forecasts are usually published on the evening before delivery, after the 12:00 auction. The results therefore show how well prices can be explained with day-ahead information; bidding before the auction would need an earlier weather forecast.

## Battery dispatch
A 1 MW / 2 MWh battery is scheduled for each day with the forecast prices and paid at the actual prices. A mixed-integer optimization finds the best schedule.

| Schedule based on | Revenue per day, Oct-Dec 2025 | Revenue per day, 2026 |
|---|---|---|
| Perfect foresight (upper limit) | 170 € (100%) | 303 € (100%) |
| **Mix** | **158 € (93%)** | **294 € (97%)** |
| XGBoost on relative prices | 159 € (94%) | 293 € (97%) |
| XGBoost, 10 years | 158 € (93%) | 292 € (96%) |
| XGBoost, only 1 year of data | 157 € (93%) | 291 € (96%) |
| Linear regression | 151 € (89%) | 292 € (96%) |
| Baseline: same hour yesterday | 134 € (79%) | 261 € (86%) |

![Battery dispatch](batterie_vergleich.png)

**Assumptions:** 90% round-trip efficiency, empty at the start and end of each day, day-ahead market only, no influence on the price. Battery wear (about 1.7-1.8 cycles per day), grid fees and trading fees are not included, so this is gross revenue, not profit. The limitation on forecast timing above applies here too.

## Lessons learned
- **Residual load drives the price.** Load minus wind and solar, and what hours with a similar residual load cost recently, are the most important features.
- **Better use of existing data beats more data sources.** Five more groups are built into `indikatoren.py`: regional and school holidays, Austria's residual load, recent forecast errors, solar and wind expansion, and power plant output. None of them helped on October 2023 to September 2025 (tested with the previous mix, the error stayed between 11.4 and 11.6 €/MWh). They are therefore off by default and can be switched on with `--indikatoren`.
- **Fuel prices are already in the power price.** Oil (FRED), monthly gas (FRED) and CO2 prices (EEX auctions) changed the validation error by less than 0.1 €/MWh. Daily gas prices are free only for the last 60 days, too short for a test. They are therefore not built in.
- **More than one year of history helps, and weighting recent data more helps further.** Tested before the residual load and neighbour features were added: on the validation period, 1 year of data gave an error of 15.0 €/MWh, 9 years with equal weights 14.9, and 9 years with a one-year half-life 14.0. On both tests the gain is larger (17.8 to 12.2 and 24.0 to 19.3 €/MWh). Much of it already comes from the second year: 2 years with equal weights reach 11.2 on October-December 2025, better than the 10-year model, but 21.3 on 2026, where 10 years is better. The settings were not changed after seeing these test results, because that would make the tests unfair.
- **Price spikes remain hard.** In 2026, the mix is off by 29 €/MWh on average above 200 €/MWh, and more often too low than too high.
- **A battery needs the right order of hours, not the exact price.** The longer history and the new features make the price forecast much better, but change the battery revenue with XGBoost by less than 2 percentage points. Even the simple baseline earns 79-86% of the maximum.

**Possible next steps:** daily gas prices with a long history, plant outages, and weather forecasts that are available before the auction.

## First insight: prices follow the weekly routine
![Average price by hour of day, workdays vs. weekends and holidays](price_profile.png)

On workdays, prices peak in the morning and in the evening. On weekends and public holidays the morning peak disappears, and the midday low falls to about 21 €/MWh, compared with 57 €/MWh on workdays. The likely reason: demand is lower on these days, while solar generation is the same.

`features.py` shows this effect. The models in `modell.py` therefore use hour, weekday and nationwide public holidays, all in local time (Europe/Berlin).

## Data
**New data comes from the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)**, where transmission system operators and power exchanges must publish it by EU law ([Regulation 543/2013](https://eur-lex.europa.eu/eli/reg/2013/543/oj)). This needs a free personal token. Without one, or if ENTSO-E is down or has gaps, the programs use Energy-Charts and then SMARD, and say so. All results above are based on the stored history, whose German values were loaded from Energy-Charts.

`compare_sources.py` checks whether the source changes the forecast error: same models, same test hours, only the source differs. This comparison has not been run yet. A large change is unlikely, because both sources should show the same forecasts from the same grid operators. The expected benefit is an official source and one more backup.

| ENTSO-E data | Published at the latest (day before delivery) | Before the 12:00 auction? |
|---|---|---|
| [Load forecast](https://transparencyplatform.zendesk.com/hc/en-us/articles/16647979768084) | 2 hours before the auction closes, so 10:00 | yes |
| [Wind and solar forecast](https://transparencyplatform.zendesk.com/hc/en-us/articles/16648445340180) | 18:00 | **no** |

The new source therefore does not remove the limitation on wind and solar forecasts described above. Sources of the data stored in this repository:

- **Source:** [Energy-Charts API](https://api.energy-charts.info/) (Fraunhofer ISE). Prices of the neighbouring markets: [SMARD](https://www.smard.de/). Price data: Bundesnetzagentur | SMARD.de, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Backup source:** if Energy-Charts is not available, `prognose.py` and `daten.py` automatically use SMARD for the German data too. Both sources give the same values (compared for parts of 2020, 2025 and 2026).
- **Extra indicators:** `indikatoren.csv.gz` from SMARD and `ferien.csv` from [OpenHolidays](https://www.openholidaysapi.org/), population-weighted by federal state.
- **Training data:** `historie.csv.gz` with hourly values since January 2016: price in €/MWh and day-ahead forecasts of load, onshore wind, offshore wind and solar for Germany in MW, plus prices in France, southern Norway and Switzerland. `zeit` is the start of the hour in UTC. Before October 2018, prices are from the former DE-AT-LU bidding zone.
- **Prices 2025:** `preise_2025.csv` for the notebook and the charts, in the same format.
- **Processing:** the auction switched from hourly to 15-minute prices for delivery from 1 October 2025. These are averaged to hourly values.

## Roadmap
- [x] Load data, baseline forecast
- [x] Calendar features
- [x] Wind, solar and load forecasts as features
- [x] Linear regression and XGBoost with a time-based train/test split
- [x] Battery dispatch strategy based on the forecast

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
python modell.py                  # train and evaluate the models (takes a few minutes)
python batterie.py                # battery dispatch (run modell.py first)
python prognose.py                # forecast tomorrow's hourly prices (needs internet, best run in the evening)
python protokoll.py               # daily log: store tomorrow's forecast, compare past ones with actual prices
python indikatoren.py             # optional: update the extra indicators (use with --indikatoren)
python daten.py                   # optional: add the latest days to historie.csv.gz
python entsoe.py                  # optional: check the ENTSO-E token
python compare_sources.py         # optional: compare ENTSO-E with the stored history (needs the token)
python -m pytest                  # tests, incl. check against look-ahead leakage
jupyter notebook 01_daten.ipynb   # optional: introduction, downloads the prices again
```
All data is included in the repository, so only the programs that load new data need internet.

**ENTSO-E token (optional):** register on the [Transparency Platform](https://transparency.entsoe.eu/), [request API access](https://transparencyplatform.zendesk.com/hc/en-us/articles/12845911031188-How-to-get-security-token) and create a token under "My Account". Copy `.env.example` to `.env` and enter the token there. Git ignores `.env`, so the token stays on your computer.

## Project structure
| File | Content |
|---|---|
| `01_daten.ipynb` | Introduction: downloads the prices and computes the baseline |
| `preise_2025.csv` | Hourly day-ahead prices for 2025 |
| `features.py` | Calendar features and the price profile chart |
| `historie.csv.gz` | Hourly prices (DE-LU, FR, NO2, CH) and load, wind and solar forecasts since 2016 |
| `daten.py` | Extends the history: ENTSO-E, then Energy-Charts, then SMARD |
| `entsoe.py` | Downloads prices and forecasts from ENTSO-E (main source, needs a token) |
| `compare_sources.py` | Compares ENTSO-E with the stored history: values and forecast error |
| `.env.example` | Template for the file with the ENTSO-E token |
| `modell.py` | Model features, linear regression, XGBoost, evaluation |
| `indikatoren.py` | Extra indicators, off by default |
| `indikatoren.csv.gz`, `ferien.csv` | Data for the extra indicators |
| `prognose.py` | Price forecast for tomorrow |
| `protokoll.py` | Daily log of real forecasts and their error (writes `protokoll.csv`) |
| `batterie.py` | Battery dispatch strategy |
| `test_modell.py`, `test_batterie.py`, `test_entsoe.py`, `conftest.py` | Tests |
| `plot_preise.py` | Price chart for 2025 |
| `ROADMAP.md` | Planned steps and evaluation rules |

## Tech
Python, pandas, scikit-learn, XGBoost, SciPy, matplotlib, Jupyter

## Author
Kevin Wahl, MSc student in Sustainable Electrical Energy Supply, University of Stuttgart
