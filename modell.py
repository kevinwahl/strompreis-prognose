"""Merkmale, Modelle und Backtest fuer die Day-Ahead-Preisprognose DE-LU.

    python modell.py      # Auswertung 2025, schreibt ergebnisse*.csv und prognose_vergleich.png

Hauptauswertung: Training Januar-September 2025, Test Oktober-Dezember 2025, nie gemischt.
Zusaetzlich: Backtest ab April mit woechentlich neu trainierten Modellen (wie im Betrieb).

Am Vortag (D-1) werden alle Stunden des Liefertags D auf einmal vorhergesagt. Genutzt werden
nur Preise bis einschliesslich D-1 und die Day-Ahead-Prognosen fuer Last, Wind und Solar.
Achtung: Die offiziellen Wind-/Solarprognosen erscheinen meist erst am Abend von D-1, also nach
der Auktion (12 Uhr). Wer vor der Auktion handeln will, braucht eine fruehere Wetterprognose.
Liefertage und Stunden sind deutsche Ortszeit.
"""
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

EXOGEN = ["load", "wind_onshore", "wind_offshore", "solar"]
TESTBEGINN = "2025-10-01"
BACKTEST_BEGINN = "2025-04-01"


def lade_csv(name="2025"):
    preis = pd.read_csv(f"preise_{name}.csv", parse_dates=["zeit"], index_col="zeit")["preis"]
    datei = Path(f"einspeisung_{name}.csv")
    exo = pd.read_csv(datei, parse_dates=["zeit"], index_col="zeit") if datei.exists() else None
    return preis, exo


def merkmale(preis, exo=None):
    """Eine Zeile je Stunde (UTC-Index). Zielstunden ohne Preis (NaN) sind erlaubt."""
    lokal = preis.index.tz_localize("UTC").tz_convert("Europe/Berlin")
    tag, stunde = lokal.tz_localize(None).normalize(), lokal.hour

    # Preise als Matrix Tag x Stunde. Bei Zeitumstellung: doppelte Stunde gemittelt, fehlende interpoliert.
    m = preis.groupby([tag, stunde]).mean().unstack().asfreq("D")
    m = m.interpolate(axis=1, limit=1, limit_area="inside")

    X = pd.DataFrame(index=preis.index)
    for d in (1, 2, 3, 7):
        X[f"preis_d{d}"] = m.shift(d).stack(future_stack=True).reindex([tag, stunde]).values
    gestern = m.shift(1)
    for name, s in {"mittel": gestern.mean(axis=1), "min": gestern.min(axis=1),
                    "max": gestern.max(axis=1), "letzte": gestern[23]}.items():
        X[f"gestern_{name}"] = s.reindex(tag).values
    X["mittel_7d"] = m.mean(axis=1).rolling(7).mean().shift(1).reindex(tag).values

    feiertage = holidays.Germany(years=range(tag.year.min(), tag.year.max() + 1))
    X["stunde"] = stunde
    X["wochentag"] = tag.day_of_week
    X["samstag"] = (tag.day_of_week == 5).astype(int)
    X["sonn_feiertag"] = [int(t.weekday() == 6 or t.date() in feiertage) for t in tag]
    X["jahr_sin"] = np.sin(2 * np.pi * tag.day_of_year / 365.25)
    X["jahr_cos"] = np.cos(2 * np.pi * tag.day_of_year / 365.25)

    if exo is not None:
        e = exo[EXOGEN].reindex(preis.index) / 1000  # GW
        e["wind"] = e.pop("wind_onshore") + e.pop("wind_offshore")
        e["residuallast"] = e["load"] - e["wind"] - e["solar"]
        e["residuallast_tagesmittel"] = e["residuallast"].groupby(tag).transform("mean")
        X = X.join(e)
    return X


class LineareRegression:
    """Eine Ridge-Regression je Tagesstunde (leicht regularisierte lineare Regression)."""

    def fit(self, X, y):
        self.modelle = {
            h: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1, 3, 13))).fit(
                X[X["stunde"] == h].drop(columns="stunde"), y[X["stunde"] == h])
            for h in range(24)}
        return self

    def predict(self, X):
        p = pd.Series(np.nan, index=X.index)
        for h, g in X.groupby("stunde"):
            p[g.index] = self.modelle[h].predict(g.drop(columns="stunde"))
        return p.values


def xgboost_modell():
    # Feste Werte, bewusst nicht auf den Testzeitraum abgestimmt.
    return XGBRegressor(n_estimators=600, learning_rate=0.04, max_depth=6, min_child_weight=5,
                        subsample=0.8, colsample_bytree=0.8, objective="reg:absoluteerror",
                        random_state=0, n_jobs=-1)


MODELLE = {"Linear regression": LineareRegression, "XGBoost": xgboost_modell}


def auswerten(X, y, testbeginn, schritt=None):
    """Test ab `testbeginn`, trainiert wird nur mit frueheren Tagen.

    Ohne `schritt` wird einmal trainiert, sonst alle `schritt` Tage neu.
    """
    ok = X.notna().all(axis=1) & y.notna()
    X, y = X[ok], y[ok]
    tag = X.index.tz_localize("UTC").tz_convert("Europe/Berlin").tz_localize(None).normalize()
    schritt = schritt or (tag.max() - pd.Timestamp(testbeginn)).days + 1
    teile = []
    for start in pd.date_range(testbeginn, tag.max(), freq=f"{schritt}D"):
        train, test = tag < start, (tag >= start) & (tag < start + pd.Timedelta(days=schritt))
        if not test.any():
            continue
        p = pd.DataFrame({"preis": y[test], "Baseline (24h)": X.loc[test, "preis_d1"]})
        for name, bauen in MODELLE.items():
            p[name] = bauen().fit(X[train], y[train]).predict(X[test])
        teile.append(p)
    return pd.concat(teile)


def kennzahlen(p):
    f = p.drop(columns="preis").sub(p["preis"], axis=0)
    t = pd.DataFrame({"MAE": f.abs().mean(), "RMSE": (f**2).mean() ** 0.5})
    t["MAE vs. Baseline"] = t["MAE"] / t.loc["Baseline (24h)", "MAE"] - 1
    return t


def wichtigkeit(X, y, testbeginn=TESTBEGINN):
    """Permutationswichtigkeit: Anstieg des Test-MAE, wenn ein Merkmal zufaellig gemischt wird."""
    ok = X.notna().all(axis=1) & y.notna()
    train, test = ok & (X.index < testbeginn), ok & (X.index >= testbeginn)
    r = permutation_importance(xgboost_modell().fit(X[train], y[train]), X[test], y[test],
                               scoring="neg_mean_absolute_error", n_repeats=3, random_state=0)
    return pd.Series(r.importances_mean, X.columns).sort_values(ascending=False)


def grafik(p, datei="prognose_vergleich.png"):
    import matplotlib.pyplot as plt

    farben = {"Baseline (24h)": "#a3a3a3", "Linear regression": "#d97706", "XGBoost": "#1f4e79"}
    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 7.5), height_ratios=[3, 2])
    woche = p[p.index >= p.index.max() - pd.Timedelta(days=14)]
    a.plot(woche.index, woche["preis"], color="black", lw=1.8, label="Actual price")
    for name in ("Linear regression", "XGBoost"):
        a.plot(woche.index, woche[name], color=farben[name], lw=1.3, label=name)
    a.set_title("Last two weeks of 2025, models trained on January-September", loc="left")
    a.set_ylabel("€/MWh")
    a.margins(x=0)
    f = p.drop(columns="preis").sub(p["preis"], axis=0).abs()
    monat = f.groupby(f.index.tz_localize("UTC").tz_convert("Europe/Berlin").strftime("%Y-%m")).mean()
    monat.plot.bar(ax=b, color=[farben[c] for c in monat], width=0.75, rot=0)
    b.set_title("MAE per month", loc="left")
    b.set_ylabel("€/MWh")
    b.set_xlabel("")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, ncol=3, loc="upper left")
        ax.set_ylim(top=ax.get_ylim()[1] * 1.15)
    fig.tight_layout()
    fig.savefig(datei, dpi=150)


if __name__ == "__main__":
    preis, exo = lade_csv()
    print("Merkmale:", "Preise + Kalender" + (" + Last/Wind/Solar" if exo is not None else
          " (einspeisung_2025.csv fehlt, erst 'python daten.py' ausfuehren)"))
    X = merkmale(preis, exo)
    for titel, beginn, schritt in [("Training Jan-Sep, Test ab", TESTBEGINN, None),
                                   ("Woechentlich neu trainiert, Test ab", BACKTEST_BEGINN, 7)]:
        p = auswerten(X, preis, beginn, schritt)
        print(f"\n{titel} {beginn} ({len(p)} Stunden)")
        print(kennzahlen(p).to_string(formatters={"MAE vs. Baseline": "{:+.0%}".format},
                                      float_format="{:.1f}".format))
        p.round(2).to_csv("ergebnisse_rollierend.csv" if schritt else "ergebnisse.csv")
        if schritt is None:
            grafik(p)
    print("\nWichtigste Merkmale XGBoost (Anstieg des MAE in €/MWh):")
    print(wichtigkeit(X, preis).head(8).round(1).to_string())
