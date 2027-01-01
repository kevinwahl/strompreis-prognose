"""Ersatz fuer fehlende Wind- und Solarprognosen: US-Wettermodell GFS (kostenlos, ohne Schluessel).

    python gfs.py         # ergaenzt gfs_archiv.npz bis heute

Nur fuer Tage, an denen die offiziellen Prognosen abends noch fehlen. Im Normalfall sind diese genauer.
Genutzt wird der Lauf von 00 UTC am Vortag (D-1), er liegt gegen 5 Uhr morgens bereit. Ein Modell, trainiert mit
frueheren Laeufen, rechnet Wind in 100 m Hoehe und Sonnenstrahlung in die deutsche Wind- und Solarmenge um.
"""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from daten import WETTER, QuelleNichtErreichbar
from modell import liefertag

ARCHIV = "gfs_archiv.npz"
ABGLEICH = 30  # Tage
URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{tag:%Y%m%d}/00/atmos/gfs.t00z.pgrb2.0p50.f{schritt:03d}"
SCHRITTE = np.arange(21, 49, 3)  # Vorhersagestunden ab 00 UTC an D-1, decken den Liefertag D ab
FELDER = [("UGRD", "100 m above ground"), ("VGRD", "100 m above ground"),
          ("DSWRF", "surface"), ("TMP", "2 m above ground")]
# Gitter ueber Deutschland (0,5 Grad), zusammengefasst zu 30 Kaesten von 2 x 2 Grad
LAT, LON = np.meshgrid(np.arange(56, 46.5, -0.5), np.arange(5, 16.5, 0.5), indexing="ij")
KAESTEN = [(LAT >= a) & (LAT < a + 2) & (LON >= o) & (LON < o + 2) for a in range(47, 56, 2) for o in range(5, 16, 2)]
N = len(KAESTEN)
# Je Lauf und Schritt: N-mal Windleistung (0-1), N-mal Windgeschwindigkeit, N-mal Strahlung, mittlere Temperatur
LEISTUNG, WIND, STRAHLUNG, TEMPERATUR = slice(0, N), slice(N, 2 * N), slice(2 * N, 3 * N), 3 * N


def _get(url, **kopf):
    for versuch in range(4):
        if versuch:
            time.sleep(2 * versuch)
        try:
            r = requests.get(url, headers=kopf, timeout=60)
            if r.ok:
                return r.content
            fehler = f"HTTP {r.status_code}"
            if r.status_code == 404:
                break
        except requests.RequestException as e:
            fehler = type(e).__name__
    raise QuelleNichtErreichbar(f"GFS-Wetterprognose nicht verfuegbar ({fehler}).")


def _feld(tag, schritt):
    """Die Werte aus FELDER auf dem Gitter. Geladen werden nur diese Teile der grossen Datei."""
    import eccodes  # nur hier noetig

    url = URL.format(tag=tag, schritt=schritt)
    zeilen = [z.split(":") for z in _get(url + ".idx").decode().splitlines()]
    werte = []
    for feld in FELDER:
        i = next((i for i, z in enumerate(zeilen) if (z[3], z[4]) == feld), None)
        if i is None:
            raise QuelleNichtErreichbar(f"GFS-Wetterprognose unvollstaendig ({feld[0]} fehlt).")
        ende = int(zeilen[i + 1][1]) - 1 if i + 1 < len(zeilen) else ""
        h = eccodes.codes_new_from_message(_get(url, Range=f"bytes={zeilen[i][1]}-{ende}"))
        welt = eccodes.codes_get_values(h).reshape(361, 720)  # ab 90 Grad Nord, 0 Grad Ost
        eccodes.codes_release(h)
        werte.append(welt[((90 - LAT) * 2).astype(int), (LON * 2).astype(int)])
    return np.stack(werte)


def verdichten(a):
    """Gitterwerte (Schritt x Feld x Lat x Lon) zu Kastenmitteln (Schritt x 3N+1)."""
    wind = np.hypot(a[:, 0], a[:, 1])
    leistung = np.clip((wind - 3) / 9, 0, 1) ** 2.2 * (wind < 25)  # grobe Kennlinie eines Windrads
    kaesten = [x[:, k].mean(axis=1) for x in (leistung, wind, a[:, 2]) for k in KAESTEN]
    return np.column_stack([*kaesten, a[:, 3].mean(axis=(1, 2))]).astype("float16")


def lade_lauf(tag):
    """GFS-Lauf von 00 UTC am Tag `tag`, gilt fuer den Liefertag danach."""
    with ThreadPoolExecutor(10) as pool:
        return verdichten(np.stack(list(pool.map(lambda s: _feld(pd.Timestamp(tag), s), SCHRITTE))))


def lade_archiv():
    with np.load(ARCHIV) as z:
        return pd.DatetimeIndex(z["tage"]), z["werte"]


def _sonnenhoehe(zeit):
    """Sinus der Sonnenhoehe (mindestens 0) je Zeitpunkt (UTC) und Kasten."""
    d, stunde = zeit.day_of_year.values[:, None], (zeit.hour + zeit.minute / 60).values[:, None]
    lat = np.radians([LAT[k].mean() for k in KAESTEN])
    lon = np.array([LON[k].mean() for k in KAESTEN])
    dek, b = np.radians(-23.44 * np.cos(2 * np.pi * (d + 10) / 365.25)), 2 * np.pi * (d - 81) / 364
    zeitgleichung = (9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)) / 60
    winkel = np.radians(15 * (stunde + zeitgleichung + lon / 15 - 12))
    return np.clip(np.sin(lat) * np.sin(dek) + np.cos(lat) * np.cos(dek) * np.cos(winkel), 0, None)


def wettermerkmale(tage, werte):
    """Eine Zeile je Stunde (UTC) der Liefertage nach den Laeufen `tage`."""
    a = np.asarray(werte, "float64")
    strahlung = a[:, :, STRAHLUNG].copy()
    for i, s in enumerate(SCHRITTE):  # jeder zweite Wert ist ein 6-h-Mittel, zerlegen in 3-h-Mittel
        if s % 6 == 0 and i:
            strahlung[:, i] = 2 * a[:, i, STRAHLUNG] - a[:, i - 1, STRAHLUNG]
    strahlung = strahlung.clip(0)
    teile = []
    for k in range(22, 48):  # Stunde [k, k+1) nach 00 UTC
        j = min((k - 21) // 3, len(SCHRITTE) - 2)
        g = (k + 0.5 - SCHRITTE[j]) / 3
        x = (1 - g) * a[:, j] + g * a[:, j + 1]
        # Strahlung: 3-h-Mittel nach dem Sonnenstand auf die Stunden verteilen
        block = (k - 21) // 3 + 1
        sonne = {h: _sonnenhoehe(tage + pd.Timedelta(hours=h + 0.5)) for h in {k, *range(SCHRITTE[block] - 3, SCHRITTE[block])}}
        mittel = sum(sonne[h] for h in range(SCHRITTE[block] - 3, SCHRITTE[block])) / 3
        solar = np.minimum(strahlung[:, block] * sonne[k] / np.maximum(mittel, 0.02), 1000)
        zeit = tage + pd.Timedelta(hours=k)
        t = pd.DataFrame(np.column_stack([x[:, LEISTUNG], x[:, WIND], solar, x[:, TEMPERATUR], sonne[k].mean(axis=1)]),
                         index=zeit, columns=[f"{n}{i}" for n in ("leistung", "wind", "strahlung") for i in range(N)]
                         + ["temperatur", "sonne"])
        t["jahrestag"], t["stunde"], t["lauf"] = zeit.day_of_year, zeit.hour, tage
        teile.append(t)
    X = pd.concat(teile).sort_index()
    return X[liefertag(X.index) == X["lauf"] + pd.Timedelta(days=1)].drop(columns="lauf").rename_axis("zeit")


def _baeume():
    return XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, min_child_weight=10, subsample=0.7,
                        colsample_bytree=0.5, objective="reg:absoluteerror", random_state=0, n_jobs=-1)


def umrechnen(X, offiziell, start, ziel):
    """Wind- und Solarmenge (MW) fuer die Zeilen `ziel`.

    Trainiert mit den offiziellen Prognosen, die mehr als ABGLEICH Tage vor `start` (UTC) liegen. An den Tagen
    danach zeigt sich, ob das Modell gerade zu hoch oder zu tief liegt, entsprechend wird das Ergebnis skaliert.
    """
    grenze = pd.Timestamp(start) - pd.Timedelta(days=ABGLEICH)
    tag = pd.Series(liefertag(X.index), X.index)
    danach = X.index[X.index >= grenze]
    ergebnis = pd.DataFrame(index=ziel)
    for name in WETTER:
        # Auslastung statt MW, damit der Zubau neuer Anlagen das Gelernte nicht veraltet
        tagesmax = offiziell[name].groupby(offiziell.index.normalize()).max()
        leistung = tagesmax.rolling(365, min_periods=200).quantile(0.98).shift(2, freq="D")
        leistung = pd.Series(leistung.reindex(X.index.normalize(), method="ffill").values, X.index)
        echt = offiziell[name].reindex(X.index)
        y = echt / leistung
        art = ("strahlung",) if name == "solar" else ("leistung", "wind")
        Z = X[[c for c in X if c.startswith(art) or c in ("sonne", "jahrestag", "stunde", "temperatur")]]
        train = (X.index < grenze) & y.notna().values
        gewicht = 0.5 ** (np.asarray((grenze - X.index[train]).days) / 365 / 2)
        p = _baeume().fit(Z[train], y[train], sample_weight=gewicht).predict(Z.loc[danach])
        if name != "solar":
            linear = make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 4, 9)))
            p = (p + linear.fit(Z[train], y[train], ridgecv__sample_weight=gewicht).predict(Z.loc[danach])) / 2
        p = pd.Series(p.clip(0), danach) * leistung[danach]
        # Abgleich: Summe der offiziellen Werte / Summe der eigenen, letzte ABGLEICH Tage bis D-1
        tage = pd.DataFrame({"echt": echt[danach], "p": p}).dropna().groupby(tag[danach]).sum()
        tage = tage.reindex(pd.date_range(tag[danach].min(), tag[danach].max()))
        summe = tage.rolling(ABGLEICH, min_periods=10).sum().shift(1)
        faktor = (summe["echt"] / summe["p"]).clip(0.7, 1.4).fillna(1)
        ergebnis[name] = (p * faktor.reindex(tag[danach]).values)[ziel]
    return ergebnis


def ersatzprognose(liefertage, offiziell):
    """Wind und Solar (MW) fuer die Liefertage, je aus dem GFS-Lauf vom Vortag."""
    liefertage = pd.DatetimeIndex(liefertage)
    erster, letzter = (t - pd.Timedelta(days=1) for t in (liefertage.min(), liefertage.max()))
    tage, werte = lade_archiv()
    tage, werte = tage[tage <= letzter], werte[tage <= letzter]
    # Laeufe, die im Archiv noch fehlen: nur die fuer den Abgleich noetigen laden
    neu = pd.date_range(erster - pd.Timedelta(days=ABGLEICH), letzter).difference(tage)
    if len(neu):
        tage, werte = tage.append(neu), np.concatenate([werte, [lade_lauf(t) for t in neu]])
    X = wettermerkmale(tage, werte)
    ziel = X.index[liefertag(X.index).isin(liefertage)]
    return umrechnen(X, offiziell, ziel[0], ziel)


if __name__ == "__main__":
    tage, werte = lade_archiv()
    for tag in pd.date_range(tage[-1] + pd.Timedelta(days=1), pd.Timestamp.now("UTC").tz_localize(None).normalize()):
        try:
            werte = np.concatenate([werte, lade_lauf(tag)[None]])
        except QuelleNichtErreichbar as e:
            print(f"{tag:%Y-%m-%d}: {e}")
            break
        tage = tage.append(pd.DatetimeIndex([tag]))
    np.savez_compressed(ARCHIV, tage=tage.values.astype("datetime64[D]"), werte=werte)
    print(f"{ARCHIV}: {len(tage)} Laeufe bis {tage[-1]:%Y-%m-%d}")
