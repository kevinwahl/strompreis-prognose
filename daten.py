"""Laedt Day-Ahead-Preise sowie Last-, Wind- und Solarprognosen von Energy-Charts
und die Day-Ahead-Preise der Nachbarlaender von SMARD (Bundesnetzagentur).

Faellt Energy-Charts aus, kommen auch die deutschen Werte von SMARD. Beide Quellen liefern
dieselben Zahlen (verglichen fuer Teile von 2020, 2025 und 2026).

    python daten.py       # ergaenzt historie.csv.gz (ab 2016) bis heute

Diese beiden APIs sind kostenlos und brauchen keinen Schluessel.

Main source for the German values is ENTSO-E, if a token is available (see entsoe.py).
Without a token, or if ENTSO-E fails, everything works as described above.
"""
import time

import pandas as pd
import requests

import entsoe

HISTORIE = "historie.csv.gz"
API = "https://api.energy-charts.info"
SMARD = "https://www.smard.de/app/chart_data"
PROGNOSEN = ["load", "wind_onshore", "wind_offshore", "solar"]
# Spalte: SMARD-Filter. Region "DE", denn "DE-LU" enthaelt auch die Last von Luxemburg.
SMARD_DE = {"preis": 4169, "load": 411, "wind_onshore": 123, "wind_offshore": 3791, "solar": 125}
NACHBARN = {"preis_fr": 254, "preis_no2": 4997, "preis_ch": 259}


class QuelleNichtErreichbar(SystemExit):
    """Beendet das Programm mit einer lesbaren Meldung, falls niemand den Fehler abfaengt."""


def _get(url, versuche=6, **params):
    """GET mit Wiederholung bei Zeitueberschreitung, Rate-Limit (429) und Serverfehlern."""
    for versuch in range(versuche):
        if versuch:
            time.sleep(3 * 2 ** (versuch - 1))
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.ok:
                return r.json()
            fehler = f"HTTP {r.status_code}"
            if r.status_code != 429 and r.status_code < 500:
                break  # Anfrage selbst abgelehnt, Wiederholen hilft nicht
        except requests.RequestException as e:
            fehler = type(e).__name__
    raise QuelleNichtErreichbar(f"{url.split('/')[2]} antwortet nicht ({fehler}).")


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
            d = _get(f"{API}/price", versuche=3, bzn=zone, start=a, end=b)
            teile.append(_stuendlich(d["unix_seconds"], d["price"], "preis"))
    return pd.concat(teile)


def lade_prognosen(start, end):
    """Day-Ahead-Prognosen fuer Last, Wind und Solar in MW."""
    spalten = []
    for typ in PROGNOSEN:
        d = _get(f"{API}/public_power_forecast", versuche=3, country="de", production_type=typ,
                 forecast_type="day-ahead", start=start, end=end)
        spalten.append(_stuendlich(d["unix_seconds"], d["forecast_values"], typ))
        time.sleep(2)  # API nicht ueberlasten
    return pd.concat(spalten, axis=1)


def lade_smard(start, end, filter_nr, region="DE"):
    """Stundenwerte von SMARD fuer die Spalten in `filter_nr`, `end` einschliesslich."""
    a, b = (t.tz_localize("Europe/Berlin").tz_convert("UTC").tz_localize(None) for t in
            (pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize() + pd.Timedelta(days=1)))
    spalten = []
    for name, nr in filter_nr.items():
        wochen = _get(f"{SMARD}/{nr}/{region}/index_hour.json")["timestamps"]  # eine Datei je Woche
        werte = []
        for w in wochen:
            beginn = pd.Timestamp(w, unit="ms")
            if beginn < b and beginn + pd.Timedelta(days=8) > a:
                werte += _get(f"{SMARD}/{nr}/{region}/{nr}_{region}_hour_{w}.json")["series"]
        s = _stuendlich([t / 1000 for t, _ in werte], [v for _, v in werte], name)
        spalten.append(s[(s.index >= a) & (s.index < b)].dropna())  # noch nicht veroeffentlicht: leer
    return pd.concat(spalten, axis=1, sort=True)


def lade_nachbarn(start, end):
    """Day-Ahead-Preise (€/MWh) in Frankreich, Suednorwegen (NO2) und der Schweiz."""
    return lade_smard(start, end, NACHBARN)


def _lade_deutschland(neu, preise_bis, prognosen_bis):
    """Fehlende deutsche Preise und Prognosen: erst Energy-Charts, bei Ausfall alles von SMARD."""
    preise, prognosen = neu <= pd.Timestamp(preise_bis), neu <= pd.Timestamp(prognosen_bis)
    try:
        teile = [lade_preise(neu, preise_bis)] if preise else []
        if prognosen:
            teile.append(lade_prognosen(f"{neu:%Y-%m-%d}", f"{pd.Timestamp(prognosen_bis):%Y-%m-%d}"))
        return teile
    except QuelleNichtErreichbar as e:
        print(f"{e} Nutze stattdessen SMARD.")
    teile = [lade_smard(neu, preise_bis, {"preis": SMARD_DE["preis"]})] if preise else []
    if prognosen:
        teile.append(lade_smard(neu, prognosen_bis, {k: SMARD_DE[k] for k in PROGNOSEN}))
    return teile


def lade_historie():
    """Gespeicherte Stundenwerte: Preise (€/MWh) und Prognosen (MW), Index in UTC."""
    return pd.read_csv(HISTORIE, parse_dates=["zeit"], index_col="zeit")


def _lade_mit_entsoe(neu, preise_bis, prognosen_bis):
    """German prices and forecasts from ENTSO-E. Failures and gaps are filled from the other sources."""
    last_day = {"preis": pd.Timestamp(preise_bis), **dict.fromkeys(entsoe.FORECASTS, pd.Timestamp(prognosen_bis))}
    last_day = {column: day for column, day in last_day.items() if neu <= day}
    if not last_day:
        return []
    token = entsoe.read_token()
    if not token:
        print("No ENTSO-E token found (see entsoe.py). Using Energy-Charts.")
        return _lade_deutschland(neu, preise_bis, prognosen_bis)
    try:
        parts = [entsoe.load_prices(token, neu, preise_bis)] if "preis" in last_day else []
        if "load" in last_day:
            parts.append(entsoe.load_forecasts(token, neu, prognosen_bis))
    except entsoe.EntsoeError as e:
        print(f"{e} Using Energy-Charts instead.")
        return _lade_deutschland(neu, preise_bis, prognosen_bis)
    df = pd.concat(parts, axis=1, sort=True)
    gaps = [c for c, day in last_day.items() if df[c].reindex(entsoe.hours(neu, day)).isna().any()]
    if gaps:
        print(f"ENTSO-E has missing values ({', '.join(gaps)}). Filling them from Energy-Charts.")
        df = df.combine_first(pd.concat(_lade_deutschland(neu, preise_bis, prognosen_bis), axis=1, sort=True))
    return [df]


def aktuelle_historie(preise_bis, prognosen_bis):
    """Historie plus alle fehlenden Tage bis einschliesslich der angegebenen Liefertage."""
    df = lade_historie()
    neu = (df.index[-1].tz_localize("UTC").tz_convert("Europe/Berlin") + pd.Timedelta(hours=1)).tz_localize(None)
    teile = _lade_mit_entsoe(neu, preise_bis, prognosen_bis)
    if not teile:
        return df
    if neu <= pd.Timestamp(preise_bis):
        teile.append(lade_nachbarn(neu, preise_bis))
    neue = pd.concat(teile, axis=1, sort=True).reindex(columns=df.columns)
    return pd.concat([df, neue]).rename_axis("zeit")


if __name__ == "__main__":
    heute = pd.Timestamp.now("Europe/Berlin").tz_localize(None).normalize()
    alt, df = len(lade_historie()), aktuelle_historie(heute, heute)
    df.round(2).to_csv(HISTORIE, compression={"method": "gzip", "mtime": 0})
    print(f"{HISTORIE}: {len(df)} Stunden ({len(df) - alt} neu) bis {df.index[-1]} UTC, "
          f"fehlende Werte: {int(df.isna().sum().sum())}")
