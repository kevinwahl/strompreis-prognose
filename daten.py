"""Laedt Day-Ahead-Preise sowie Last-, Wind- und Solarprognosen von Energy-Charts.

    python daten.py                                   # Jahr 2025 -> preise_2025.csv, einspeisung_2025.csv
    python daten.py --start 2026-01-01 --end 2026-06-30 --name 2026h1
"""
import argparse
import time

import pandas as pd
import requests

API = "https://api.energy-charts.info"
PROGNOSEN = ["load", "wind_onshore", "wind_offshore", "solar"]


def _get(pfad, **params):
    """GET mit Wiederholung bei Rate-Limit (429) und Serverfehlern."""
    for versuch in range(6):
        r = requests.get(f"{API}/{pfad}", params=params, timeout=60)
        if r.status_code != 429 and r.status_code < 500:
            break
        time.sleep(5 * 2**versuch)
    r.raise_for_status()
    return r.json()


def _stuendlich(sekunden, werte, name):
    zeit = pd.to_datetime(sekunden, unit="s")
    s = pd.Series(pd.to_numeric(pd.Series(werte), errors="coerce").values, index=zeit, name=name)
    s.index.name = "zeit"
    return s.resample("1h").mean()


def lade_preise(start, end):
    """Preise in €/MWh. Vor dem 1.10.2018 gilt die damalige Gebotszone DE-AT-LU."""
    start, end = f"{pd.Timestamp(start):%Y-%m-%d}", f"{pd.Timestamp(end):%Y-%m-%d}"
    teile = []
    for zone, a, b in [("DE-AT-LU", start, min(end, "2018-09-30")), ("DE-LU", max(start, "2018-10-01"), end)]:
        if a <= b:
            d = _get("price", bzn=zone, start=a, end=b)
            teile.append(_stuendlich(d["unix_seconds"], d["price"], "preis"))
    return pd.concat(teile)


def lade_prognosen(start, end):
    """Day-Ahead-Prognosen fuer Last, Wind und Solar in MW."""
    spalten = []
    for typ in PROGNOSEN:
        d = _get("public_power_forecast", country="de", production_type=typ,
                 forecast_type="day-ahead", start=start, end=end)
        spalten.append(_stuendlich(d["unix_seconds"], d["forecast_values"], typ))
        time.sleep(2)  # API nicht ueberlasten
    return pd.concat(spalten, axis=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--start", default="2025-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--name", default="2025", help="Endung der CSV-Dateien")
    a = p.parse_args()
    for datei, df in [("preise", lade_preise(a.start, a.end)), ("einspeisung", lade_prognosen(a.start, a.end))]:
        df.to_csv(f"{datei}_{a.name}.csv")
        print(f"{datei}_{a.name}.csv: {len(df)} Stunden, fehlende Werte: {int(df.isna().sum().sum())}")
