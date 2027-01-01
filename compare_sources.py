"""Does ENTSO-E as data source change the forecast error?

    python compare_sources.py                 # takes a few minutes
    python compare_sources.py --values-only   # only compare the numbers, no models
    python compare_sources.py --refresh       # download the ENTSO-E data again

1. Compares prices and forecasts from ENTSO-E with the stored history (historie.csv.gz) hour by hour.
2. Trains the same models once with each source, on data up to September 2025, and tests both on the
   same hours of October to December 2025.

To be fair, only the source changes: same models, same settings, same test hours, same actual prices
for the score, same neighbour prices (SMARD). The ENTSO-E download is stored in entsoe_history.csv.gz,
which Git ignores.
"""
import sys
from pathlib import Path

import pandas as pd

import entsoe
from daten import lade_historie
from modell import AUSWERTUNGEN, auswerten, kennzahlen, merkmale

CACHE = "entsoe_history.csv.gz"
COLUMNS = ["preis", *entsoe.FORECASTS]
TOLERANCE = {"preis": 0.01}  # €/MWh, for the other columns 1 MW: rounding, not a real difference
_, TEST_START, TEST_END, _, _ = AUSWERTUNGEN[0]


def load_entsoe(history, refresh=False):
    """ENTSO-E values for the whole history up to the end of the test, from the cache if possible."""
    if Path(CACHE).exists() and not refresh:
        print(f"Using the stored download {CACHE} (--refresh loads it again).")
        return pd.read_csv(CACHE, parse_dates=["zeit"], index_col="zeit")
    token = entsoe.read_token()
    if not token:
        raise SystemExit("No ENTSO-E token found. Run python entsoe.py first, it explains the setup.")
    start = history.index[0].tz_localize("UTC").tz_convert("Europe/Berlin").tz_localize(None)
    print(f"Downloading {start:%Y-%m-%d} to {TEST_END} from ENTSO-E ...", flush=True)
    try:
        df = pd.concat([entsoe.load_prices(token, start, TEST_END),
                        entsoe.load_forecasts(token, start, TEST_END)], axis=1).rename_axis("zeit")
    except entsoe.EntsoeError as e:
        raise SystemExit(str(e))
    df.round(2).to_csv(CACHE, compression={"method": "gzip", "mtime": 0})
    return df


def compare_values(history, new):
    """One row per column: how often and how far the two sources differ."""
    rows = {}
    for c in COLUMNS:
        a, b = history[c], new[c].reindex(history.index)
        d = (a - b).abs()[a.notna() & b.notna()]
        rows[c] = {"hours": len(d), "missing": int((a.notna() & b.isna()).sum()),
                   "identical": (d <= TOLERANCE.get(c, 1)).mean(), "mean diff": d.mean(), "max diff": d.max()}
    return pd.DataFrame(rows).T


def compare_errors(history, new):
    """Test error with each source, on the hours that both can forecast."""
    replaced = history.copy()
    replaced[COLUMNS] = new[COLUMNS].reindex(history.index)
    results = {}
    for name, df in {"Energy-Charts": history, "ENTSO-E": replaced}.items():
        print(f"Training with {name} ...", flush=True)
        results[name] = auswerten(merkmale(df["preis"], df), df["preis"], TEST_START, TEST_END)
    hours = results["Energy-Charts"].index.intersection(results["ENTSO-E"].index)
    table = {}
    for name, p in results.items():
        table[name] = kennzahlen(p.loc[hours].assign(preis=history["preis"].reindex(hours)))["MAE"]
    table = pd.DataFrame(table)
    table["change"] = table["ENTSO-E"] - table["Energy-Charts"]
    return table, len(hours)


if __name__ == "__main__":
    history = lade_historie().loc[:entsoe.hours(TEST_END, TEST_END)[-1]]
    new = load_entsoe(history, "--refresh" in sys.argv)
    test = entsoe.hours(TEST_START, TEST_END)
    for title, part in (("Whole history", history), ("Test period", history.loc[test])):
        print(f"\n{title}, stored history vs. ENTSO-E (€/MWh and MW):")
        print(compare_values(part, new).to_string(formatters={
            "hours": "{:.0f}".format, "missing": "{:.0f}".format, "identical": "{:.1%}".format,
            "mean diff": "{:.2f}".format, "max diff": "{:.1f}".format}))
    if "--values-only" in sys.argv:
        raise SystemExit
    print()
    table, n = compare_errors(history, new)
    print(f"\nMAE in €/MWh, test {TEST_START} to {TEST_END} ({n} hours):")
    print(table.to_string(float_format="{:.2f}".format, formatters={"change": "{:+.2f}".format}))
