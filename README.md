# Day-Ahead Electricity Price Forecast (DE-LU)

Forecasting hourly day-ahead electricity prices for the German-Luxembourg bidding zone with Python and machine learning.

**Status (January 2027):** forecast models and battery dispatch are done. The main model averages three XGBoost models and linear regression, trained on up to 10 years of data. It cuts the baseline error by 65% on October-December 2025 and by 66% on 2026. A battery scheduled with it earns 94-97% of the maximum possible revenue.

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
3. **Models:** linear regression first because it is easy to interpret, then XGBoost to capture non-linear effects. The final forecast is the average of three XGBoost variants and linear regression (mix).
4. **Application:** use the forecast to schedule a battery and compare its revenue with perfect foresight.

**Evaluation:** models are trained on data up to September 2025 and tested on October-December 2025. A second test covers 2026, with retraining every 4 weeks. The data is never shuffled, because a model must not learn from the future it is supposed to predict.

## Results
**Test 1:** trained on data up to September 2025, tested on October-December 2025.

| Model | MAE (€/MWh) | RMSE (€/MWh) | MAE vs. baseline |
|---|---|---|---|
| Baseline: same hour yesterday | 25.7 | 40.2 | |
| Linear regression (ridge, one model per hour) | 10.8 | 17.7 | -58% |
| XGBoost, only 1 year of data | 10.6 | 20.4 | -59% |
| XGBoost, 10 years | 8.9 | 15.3 | -66% |
| XGBoost on relative prices, 10 years | 9.5 | 18.5 | -63% |
| XGBoost with a separate model for price spikes | 9.2 | 18.0 | -64% |
| **Mix of the last three and linear regression** | **8.9** | **16.2** | **-65%** |

**Test 2:** 1 January to 23 December 2026, retrained every 4 weeks (as in real operation).

| Model | MAE (€/MWh) | RMSE (€/MWh) | MAE vs. baseline |
|---|---|---|---|
| Baseline: same hour yesterday | 35.5 | 58.5 | |
| Linear regression | 14.5 | 26.9 | -59% |
| XGBoost, only 1 year of data | 14.5 | 29.3 | -59% |
| XGBoost, 10 years | 12.9 | 26.5 | -63% |
| XGBoost on relative prices, 10 years | 12.2 | 24.5 | -66% |
| XGBoost with a separate model for price spikes | 12.3 | 24.8 | -65% |
| **Mix of the last three and linear regression** | **12.1** | **24.0** | **-66%** |

2026 was harder to predict: prices were higher (132 €/MWh on average, 89 in 2025) and more volatile. In that year, the average of the four models is better than each of them.

![Backtest](prognose_vergleich.png)

MAE is the mean absolute error, i.e. how far the forecast is off on average.

## Model
The main model is the plain average of four models: XGBoost, XGBoost on relative prices, XGBoost with a separate model for price spikes, and linear regression. The relative variant predicts how far a price is from the current price level, in units of the recent price spread. Trees cannot predict price levels they have never seen, so this helps when the level changes. On October 2023 to September 2025 the mix has an error of 9.4 €/MWh (XGBoost alone 9.7). It does not win everywhere: on October-December 2025, XGBoost alone is slightly better.

**Price spikes:** a small classifier estimates the risk of a spike for each hour (price more than 2 standard deviations above the mean of the last 28 days). This risk weights two models: at 20% risk, the spike model counts 20% and the normal model 80%. Tested before the Swiss price was added: this changes the error over all periods from 11.51 to 11.48 €/MWh, so it is practically neutral. It recognizes 393 of 709 spike hours, with 128 false alarms, but the size of a spike remains hard to predict.

- **Prices:** same hour 1, 2, 3 and 7 days ago; yesterday's mean, min, max and last hour; 7-day mean
- **Calendar:** hour, weekday, public holidays, season (German local time, including clock changes)
- **Day-ahead forecasts:** load, wind, solar and the resulting residual load
- **Course of the residual load:** change from yesterday, the hours before and after, daily maximum and minimum
- **Price at similar residual load:** average price of the 40 hours with the most similar residual load in the previous 28 days. It carries the current price level, including fuel costs.
- **Fast price level:** the same idea, but the weight halves every 2 or 5 days, and one version prefers days of the same type (workday or day off). Plus: how far the last 1, 3 and 7 days were from the 28-day expectation.
- **Neighbouring markets:** yesterday's prices in France, southern Norway (NO2) and Switzerland
- **Swiss price for the delivery day:** the Swiss auction closes at 11:00 and publishes from 11:10, before the German auction closes at 12:00. Features: the price itself, its daily mean, its change from yesterday, and yesterday's gap between Germany and Switzerland. If it is missing, `prognose.py` trains without it and says so. The free sources are slower than the exchange: on 27 December 2026, SMARD did not have it at 11:20 or 11:46. Using it before the German auction would need a faster source, such as the exchange itself.

All groups were chosen because they lowered the error on October 2023 to September 2025.

**Effect of the Swiss price:** the error of the mix falls from 10.5 to 9.4 €/MWh on October 2023 to September 2025, from 9.4 to 8.9 on October-December 2025 and from 14.1 to 12.1 on 2026 (34% of the baseline). The idea comes from [Mascarenhas et al. (2025)](https://arxiv.org/abs/2507.13250), who use earlier auctions to forecast Belgium and Sweden.

**Why the fast price level was added:** on 26 December 2026 the previous mix was off by 30.6 €/MWh. Prices had fallen quickly since mid-December (gas at the TTF hub fell from about 85 to 64 €/MWh during the month), but the 28-day average still expected the old level. With the new features and the relative model, the error on that day fell to 21.8 €/MWh (22.0 with the spike model added later, both without the Swiss price). That day prompted the search, so it is not an independent test. On the validation period the error fell from 11.5 to 10.5 €/MWh, and on 24 December to 1 January from 10.9 to 9.4 (2023) and from 9.3 to 8.9 (2024).

**Training data:** up to 10 years before the forecast day. Price levels changed a lot (30 €/MWh on average in 2020, 235 in 2022), so recent data counts more: the weight halves with every year of age. History length and weighting were chosen on October 2024 to September 2025, before both tests.

**Limitation:** the official wind and solar forecasts are usually published on the evening before delivery, after the 12:00 auction. The results therefore show how well prices can be explained with day-ahead information; bidding before the auction would need an earlier weather forecast.

**Test with an earlier weather forecast:** the US weather model GFS (free, 00 UTC run, available around 5:00 on the day before delivery) gives wind at 100 m, solar radiation and temperature. A model trained on earlier days turns them into German wind and solar generation. Its values differ from the official forecasts by 1.6 GW (onshore wind), 0.5 GW (offshore wind) and 0.8 GW (solar) on average in 2026. With them instead of the official wind and solar forecasts, the mix reaches:

| Period | Official forecasts (evening) | GFS (morning) | GFS vs. baseline |
|---|---|---|---|
| October 2023 - September 2025 | 9.4 | 10.1 | -63% |
| October-December 2025 | 8.9 | 10.0 | -61% |
| 2026 | 12.1 | 12.9 | -64% |

This still uses the official load forecast, which SMARD already shows in the morning (checked on 27 December 2026 at 10:28). The error is higher, so the official forecasts remain the normal input.

**GFS as a stand-in:** on 31 December 2026 the official wind and solar forecasts for the next day were still missing shortly before midnight, so no forecast was possible. On such days `prognose.py` and `protokoll.py` now use GFS and say so (`gfs.py`, column `wetter` in `protokoll.csv`). Official values are never replaced. The price models are still trained on official forecasts, and only the missing days come from GFS. If every day were such a day, the error would be 9.8 instead of 8.9 €/MWh on October-December 2025 and 13.3 instead of 12.1 on 2026 (38% of the baseline). The official load forecast is still needed.

## Battery dispatch
A 1 MW / 2 MWh battery is scheduled for each day with the forecast prices and paid at the actual prices. A mixed-integer optimization finds the best schedule.

| Schedule based on | Revenue per day, Oct-Dec 2025 | Revenue per day, 2026 |
|---|---|---|
| Perfect foresight (upper limit) | 170 € (100%) | 303 € (100%) |
| **Mix** | **160 € (94%)** | **295 € (97%)** |
| XGBoost with a separate model for price spikes | 159 € (94%) | 294 € (97%) |
| XGBoost on relative prices | 160 € (94%) | 294 € (97%) |
| XGBoost, 10 years | 159 € (94%) | 292 € (96%) |
| XGBoost, only 1 year of data | 160 € (94%) | 290 € (96%) |
| Linear regression | 153 € (90%) | 292 € (96%) |
| Baseline: same hour yesterday | 134 € (79%) | 261 € (86%) |

![Battery dispatch](batterie_vergleich.png)

**Assumptions:** 90% round-trip efficiency, empty at the start and end of each day, day-ahead market only, no influence on the price. Battery wear (about 1.7-1.8 cycles per day), grid fees and trading fees are not included, so this is gross revenue, not profit. The limitation on forecast timing above applies here too.

## Lessons learned
- **Residual load drives the price.** Load minus wind and solar, and what hours with a similar residual load cost recently, are the most important features.
- **Better use of existing data beats more data sources.** Five more groups are built into `indikatoren.py`: regional and school holidays, Austria's residual load, recent forecast errors, solar and wind expansion, and power plant output. None of them helped on October 2023 to September 2025 (tested with the previous mix, the error stayed between 11.4 and 11.6 €/MWh). They are therefore off by default and can be switched on with `--indikatoren`.
- **Fuel prices are already in the power price.** Oil (FRED), monthly gas (FRED) and CO2 prices (EEX auctions) changed the validation error by less than 0.1 €/MWh. Daily gas prices are free only for the last 60 days, too short for a test. They are therefore not built in. The same holds for the temperature in France (9 stations, NOAA): even with a perfect weather forecast, the validation error falls by only 0.03 €/MWh.
- **More than one year of history helps, and weighting recent data more helps further.** Tested before the residual load and neighbour features were added: on the validation period, 1 year of data gave an error of 15.0 €/MWh, 9 years with equal weights 14.9, and 9 years with a one-year half-life 14.0. On both tests the gain is larger (17.8 to 12.2 and 24.0 to 19.3 €/MWh). Much of it already comes from the second year: 2 years with equal weights reach 11.2 on October-December 2025, better than the 10-year model, but 21.3 on 2026, where 10 years is better. The settings were not changed after seeing these test results, because that would make the tests unfair.
- **Large price jumps are underestimated, but there is no simple fix.** From 29 to 31 December 2026 the forecast was 11-13 €/MWh too low on three days in a row while prices rose from 33 to 84 €/MWh. In the backtests, days whose price rises by more than 30 €/MWh are forecast 7-8 €/MWh too low on average, and after large falls the forecast tends to be too high. This is only visible afterwards: the error of one day says almost nothing about the next (correlation 0.14 on validation, -0.01 on 2026). Correcting by recent errors lowers the validation error by less than 1% and slightly raises both test errors. Amplifying predicted jumps does not help either. No correction is built in.
- **Price spikes remain hard.** In 2026, the mix is off by 24 €/MWh on average above 200 €/MWh, and more often too low than too high.
- **A battery needs the right order of hours, not the exact price.** The longer history and the new features make the price forecast much better, but change the battery revenue with XGBoost by less than 2 percentage points. Even the simple baseline earns 79-86% of the maximum.

**Possible next steps:** daily gas prices with a long history and plant outages.

## First insight: prices follow the weekly routine
![Average price by hour of day, workdays vs. weekends and holidays](price_profile.png)

On workdays, prices peak in the morning and in the evening. On weekends and public holidays the morning peak disappears, and the midday low falls to about 21 €/MWh, compared with 57 €/MWh on workdays. The likely reason: demand is lower on these days, while solar generation is the same.

`features.py` shows this effect. The models in `modell.py` therefore use hour, weekday and nationwide public holidays, all in local time (Europe/Berlin).

## Data
- **Source:** [Energy-Charts API](https://api.energy-charts.info/) (Fraunhofer ISE). Prices of the neighbouring markets: [SMARD](https://www.smard.de/). Price data: Bundesnetzagentur | SMARD.de, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Backup source:** if Energy-Charts is not available, `prognose.py` and `daten.py` automatically use SMARD for the German data too. The same happens for single missing values, for example if Energy-Charts answers but does not have the next day yet. Both sources give the same values (compared for parts of 2020, 2025 and 2026).
- **Extra indicators:** `indikatoren.csv.gz` from SMARD and `ferien.csv` from [OpenHolidays](https://www.openholidaysapi.org/), population-weighted by federal state.
- **Weather stand-in:** `gfs_archiv.npz` with the 00 UTC runs of the US weather model [GFS](https://registry.opendata.aws/noaa-gfs-bdp-pds/) (NOAA) since 2021, averaged over 30 boxes of 2 x 2 degrees around Germany. `python gfs.py` adds newer runs.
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
python -m pytest                  # tests, incl. check against look-ahead leakage
jupyter notebook 01_daten.ipynb   # optional: introduction, downloads the prices again
```
All data is included in the repository, so only `prognose.py`, `daten.py` and the notebook need internet.

## Project structure
| File | Content |
|---|---|
| `01_daten.ipynb` | Introduction: downloads the prices and computes the baseline |
| `preise_2025.csv` | Hourly day-ahead prices for 2025 |
| `features.py` | Calendar features and the price profile chart |
| `historie.csv.gz` | Hourly prices (DE-LU, FR, NO2, CH) and load, wind and solar forecasts since 2016 |
| `daten.py` | Downloads prices and forecasts (Energy-Charts, backup SMARD), extends the history |
| `modell.py` | Model features, linear regression, XGBoost, evaluation |
| `indikatoren.py` | Extra indicators, off by default |
| `indikatoren.csv.gz`, `ferien.csv` | Data for the extra indicators |
| `prognose.py` | Price forecast for tomorrow |
| `protokoll.py` | Daily log of real forecasts and their error (writes `protokoll.csv`) |
| `batterie.py` | Battery dispatch strategy |
| `test_modell.py`, `test_batterie.py` | Tests |
| `plot_preise.py` | Price chart for 2025 |
| `ROADMAP.md` | Planned steps and evaluation rules |

## Tech
Python, pandas, scikit-learn, XGBoost, SciPy, matplotlib, Jupyter

## Author
Kevin Wahl, MSc student in Sustainable Electrical Energy Supply, University of Stuttgart
