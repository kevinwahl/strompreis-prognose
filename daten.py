"""Laedt Day-Ahead-Preise sowie Last-, Wind- und Solarprognosen von Energy-Charts
und die Day-Ahead-Preise der Nachbarlaender von SMARD.

    python daten.py       # ergaenzt historie.csv.gz (ab 2016) bis heute

Beide APIs sind kostenlos und brauchen keinen Schluessel.
"""
import time

import pandas as pd
import requests

HISTORIE = "historie.csv.gz"
API = "https://api.energy-charts.info"
SMARD = "https://www.smard.de/app/chart_data"
PROGNOSEN = ["load", "wind_onshore", "wind_offshore", "solar"]
NACHBARN = {"preis_fr": 254, "preis_no2": 4997, "preis_ch": 259}  # Spalte: SMARD-Filter


def _get(url, **params):
    """GET mit Wiederholung bei Zeitueberschreitung, Rate-Limit (429) und Serverfehlern."""
    for versuch in range(6):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
                return r.json()
            fehler = f"HTTP {r.status_code}"
        except (requests.Timeout, requests.ConnectionError) as e:
            fehler = type(e).__name__
        time.sleep(3 * 2**versuch)
    raise SystemExit(f"{url.split('/')[2]} antwortet nicht ({fehler}). Bitte spaeter noch einmal versuchen.")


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
            d = _get(f"{API}/price", bzn=zone, start=a, end=b)
            teile.append(_stuendlich(d["unix_seconds"], d["price"], "preis"))
    return pd.concat(teile)


def lade_prognosen(start, end):
    """Day-Ahead-Prognosen fuer Last, Wind und Solar in MW."""
    spalten = []
    for typ in PROGNOSEN:
        d = _get(f"{API}/public_power_forecast", country="de", production_type=typ,
                 forecast_type="day-ahead", start=start, end=end)
        spalten.append(_stuendlich(d["unix_seconds"], d["forecast_values"], typ))
        time.sleep(2)  # API nicht ueberlasten
    return pd.concat(spalten, axis=1)


def lade_nachbarn(start, end):
    """Day-Ahead-Preise (€/MWh) in Frankreich, Suednorwegen (NO2) und der Schweiz, `end` einschliesslich."""
    a, b = (t.tz_localize("Europe/Berlin").tz_convert("UTC").tz_localize(None) for t in
            (pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize() + pd.Timedelta(days=1)))
    spalten = []
    for name, nr in NACHBARN.items():
        wochen = _get(f"{SMARD}/{nr}/DE/index_hour.json")["timestamps"]  # eine Datei je Woche
        werte = []
        for w in wochen:
            beginn = pd.Timestamp(w, unit="ms")
            if beginn < b and beginn + pd.Timedelta(days=8) > a:
                werte += _get(f"{SMARD}/{nr}/DE/{nr}_DE_hour_{w}.json")["series"]
        s = _stuendlich([t / 1000 for t, _ in werte], [v for _, v in werte], name)
        spalten.append(s[(s.index >= a) & (s.index < b)])
    return pd.concat(spalten, axis=1)


def lade_historie():
    """Gespeicherte Stundenwerte: Preise (€/MWh) und Prognosen (MW), Index in UTC."""
    return pd.read_csv(HISTORIE, parse_dates=["zeit"], index_col="zeit")


def aktuelle_historie(preise_bis, prognosen_bis):
    """Historie plus alle fehlenden Tage bis einschliesslich der angegebenen Liefertage."""
    df = lade_historie()
    neu = (df.index[-1].tz_localize("UTC").tz_convert("Europe/Berlin") + pd.Timedelta(hours=1)).tz_localize(None)
    teile = []
    if neu <= pd.Timestamp(preise_bis):
        teile += [lade_preise(neu, preise_bis), lade_nachbarn(neu, preise_bis)]
    if neu <= pd.Timestamp(prognosen_bis):
        teile.append(lade_prognosen(f"{neu:%Y-%m-%d}", f"{pd.Timestamp(prognosen_bis):%Y-%m-%d}"))
    if not teile:
        return df
    neue = pd.concat(teile, axis=1).reindex(columns=df.columns)
    return pd.concat([df, neue]).rename_axis("zeit")


if __name__ == "__main__":
    heute = pd.Timestamp.now("Europe/Berlin").tz_localize(None).normalize()
    alt, df = len(lade_historie()), aktuelle_historie(heute, heute)
    df.round(2).to_csv(HISTORIE, compression={"method": "gzip", "mtime": 0})
    print(f"{HISTORIE}: {len(df)} Stunden ({len(df) - alt} neu) bis {df.index[-1]} UTC, "
          f"fehlende Werte: {int(df.isna().sum().sum())}")
