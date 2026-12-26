"""Zusaetzliche Indikatoren, zuschaltbar mit --indikatoren. Standard: aus.

    python indikatoren.py                 # ergaenzt indikatoren.csv.gz bis morgen
    python modell.py --indikatoren        # Auswertung mit allen Indikatoren
    python prognose.py --indikatoren      # Prognose mit allen Indikatoren

Auf Oktober 2023 bis September 2025 (Auswahlzeitraum) hat keine der Gruppen die Prognose
verbessert, deshalb nutzt das Hauptmodell sie nicht:
- Kalender: regionale Feiertage und Schulferien (nach Bevoelkerung gewichtet), Brueckentage, 24.12.-1.1.
- Oesterreich: Residuallast am Liefertag
- Prognosefehler: wie stark die Residuallast-Prognose zuletzt danebenlag
- Ausbau: hoechste Solar- und Windprognose der letzten 365 Tage
- Kraftwerke: hoechste Erzeugung aus Braunkohle, Steinkohle und Gas der letzten 14 Tage

Istwerte (Erzeugung, Last) erscheinen verspaetet und werden nur bis D-2 genutzt.
Quellen: SMARD (Bundesnetzagentur) und OpenHolidays, beide kostenlos und ohne Schluessel.
"""
import holidays
import pandas as pd

from daten import _get, lade_smard

DATEI, FERIEN = "indikatoren.csv.gz", "ferien.csv"
SPALTEN = {"at_load": (411, "AT"), "at_wind": (123, "AT"), "at_solar": (125, "AT"),
           "ist_load": (410, "DE"), "ist_wind_onshore": (4067, "DE"), "ist_wind_offshore": (1225, "DE"),
           "ist_solar": (4068, "DE"), "ist_braunkohle": (1223, "DE"), "ist_steinkohle": (4069, "DE"),
           "ist_gas": (4071, "DE")}
# Einwohner in Mio.
LAENDER = dict(BW=11.3, BY=13.4, BE=3.8, BB=2.6, HB=.7, HH=1.9, HE=6.4, MV=1.6, NI=8.1, NW=18.1,
               RP=4.2, SL=1.0, SN=4.1, ST=2.2, SH=3.0, TH=2.1)


def lade_indikatoren():
    return pd.read_csv(DATEI, parse_dates=["zeit"], index_col="zeit")


def aktuelle_indikatoren(bis):
    """Gespeicherte Werte, die letzten 5 Tage davon neu geladen (Istwerte kommen verspaetet)."""
    alt = lade_indikatoren()
    start = alt.index[-1].tz_localize("UTC").tz_convert("Europe/Berlin").tz_localize(None).normalize() - pd.Timedelta(days=5)
    neu = pd.concat([lade_smard(start, bis, {n: nr}, region) for n, (nr, region) in SPALTEN.items()], axis=1, sort=True)
    return pd.concat([alt[alt.index < neu.index[0]], neu]).rename_axis("zeit")


def lade_ferien(jahre):
    """Anteil der Bevoelkerung in Bundeslaendern mit Schulferien, je Tag."""
    tage = set()
    for jahr in jahre:
        for f in _get("https://openholidaysapi.org/SchoolHolidays", countryIsoCode="DE", languageIsoCode="DE",
                      validFrom=f"{jahr}-01-01", validTo=f"{jahr}-12-31"):
            for land in f["subdivisions"]:
                tage |= {(t, land["code"].split("-")[1]) for t in pd.date_range(f["startDate"], f["endDate"])}
    anteil = pd.Series(0.0, pd.date_range(f"{min(jahre)}-01-01", f"{max(jahre)}-12-31"), name="ferien_anteil")
    for tag, land in tage:
        if tag in anteil.index:
            anteil[tag] += LAENDER[land] / sum(LAENDER.values())
    return anteil.rename_axis("tag")


def _tageswert(s, tag, verzug):
    """Tageswerte `s` bis einschliesslich D-`verzug`, Luecken bis 5 Tage mit dem letzten bekannten Wert."""
    alle = pd.date_range(min(tag.min(), s.index.min()), tag.max())
    return s.reindex(alle).shift(verzug).ffill(limit=5).reindex(tag).values


def zusatzmerkmale(X, df, ind, tag):
    """Ergaenzt die Merkmalstabelle `X`. df: Historie, ind: Indikatoren, tag: Liefertag je Zeile."""
    from modell import liefertag

    X, ind_tag = X.copy(), liefertag(ind.index)
    tage = pd.date_range(tag.min(), tag.max())
    regional = {l: holidays.Germany(subdiv=l, years=range(tage[0].year, tage[-1].year + 1)) for l in LAENDER}
    feiertag = pd.Series([sum(w for l, w in LAENDER.items() if t.date() in regional[l]) for t in tage],
                         tage) / sum(LAENDER.values())
    frei = (tage.day_of_week >= 5) | (feiertag > 0.5)
    X["feiertag_anteil"] = feiertag.reindex(tag).values
    X["brueckentag"] = (~frei & frei.shift(1, fill_value=False) & frei.shift(-1, fill_value=False)
                        ).astype(int).reindex(tag).values
    X["vortag_frei"] = frei.shift(1, fill_value=False).astype(int).reindex(tag).values
    X["weihnachtszeit"] = (((tag.month == 12) & (tag.day >= 24)) | ((tag.month == 1) & (tag.day == 1))).astype(int)
    X["ferien_anteil"] = pd.read_csv(FERIEN, parse_dates=["tag"], index_col="tag")["ferien_anteil"].reindex(tag).values

    at = ((ind["at_load"] - ind["at_wind"] - ind["at_solar"]) / 1000).reindex(X.index).interpolate(limit=3, limit_area="inside")
    X["at_residuallast"] = at
    X["at_residuallast_mittel"] = at.groupby(tag).transform("mean")

    ist = ind["ist_load"] - ind["ist_wind_onshore"] - ind["ist_wind_offshore"] - ind["ist_solar"]
    prognose = df["load"] - df["wind_onshore"] - df["wind_offshore"] - df["solar"]
    fehler = ((ist - prognose.reindex(ist.index)) / 1000).groupby(ind_tag)
    X["prognosefehler_7d"] = _tageswert(fehler.mean().rolling(7, min_periods=4).mean(), tag, 2)
    X["prognosefehler_abs_7d"] = _tageswert(fehler.apply(lambda f: f.abs().mean()).rolling(7, min_periods=4).mean(), tag, 2)

    for name in ("solar", "wind_onshore"):
        X[f"ausbau_{name}"] = _tageswert((df[name] / 1000).groupby(liefertag(df.index)).max().rolling(365, min_periods=100).max(), tag, 1)
    for name in ("braunkohle", "steinkohle", "gas"):
        X[f"kraftwerke_{name}"] = _tageswert((ind[f"ist_{name}"] / 1000).groupby(ind_tag).max().rolling(14, min_periods=7).max(), tag, 2)
    return X


if __name__ == "__main__":
    morgen = pd.Timestamp.now("Europe/Berlin").tz_localize(None).normalize() + pd.Timedelta(days=1)
    df = aktuelle_indikatoren(morgen)
    df.round(1).to_csv(DATEI, compression={"method": "gzip", "mtime": 0})
    lade_ferien(range(2015, morgen.year + 2)).round(3).to_csv(FERIEN)
    print(f"{DATEI}: {len(df)} Stunden bis {df.index[-1]} UTC")
