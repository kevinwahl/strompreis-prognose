"""Merkmale, Modelle und Auswertung fuer die Day-Ahead-Preisprognose DE-LU.

    python modell.py                  # dauert einige Minuten, schreibt ergebnisse*.csv und prognose_vergleich.png
    python modell.py --indikatoren    # nur Kennzahlen, mit den Zusatz-Indikatoren aus indikatoren.py

Hauptmodell ist die Mischung (Mix): Mittelwert aus XGBoost, XGBoost auf relative Preise,
XGBoost mit eigenem Modell fuer Preisspitzen und linearer Regression.

Training: bis zu 10 Jahre Historie. Neuere Daten zaehlen mehr, weil sich das Preisniveau stark
aendert (2020: 30 €/MWh, 2022: 235 €/MWh). Das Gewicht halbiert sich mit jedem Jahr Alter.
Laenge und Halbwertszeit wurden auf Oktober 2024 bis September 2025 ausgewaehlt, also vor den Tests.

Auswertung (nie gemischt, trainiert wird immer nur mit frueheren Tagen):
1. Training bis September 2025, Test Oktober-Dezember 2025.
2. Test auf 2026, Modelle alle 4 Wochen neu trainiert (wie im Betrieb).

Am Vortag (D-1) werden alle Stunden des Liefertags D auf einmal vorhergesagt. Genutzt werden
nur Preise bis einschliesslich D-1 (auch der Nachbarlaender), die Day-Ahead-Prognosen fuer Last, Wind und Solar
und die Schweizer Preise fuer D: Diese Auktion schliesst um 11 Uhr, ihr Ergebnis kommt ab 11:10 Uhr.
Achtung: Die offiziellen Wind-/Solarprognosen erscheinen meist erst am Abend von D-1, also nach
der Auktion (12 Uhr). Wer vor der Auktion handeln will, braucht eine fruehere Wetterprognose.
Liefertage und Stunden sind deutsche Ortszeit.
"""
import sys

import holidays
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from daten import NACHBARN, lade_historie

EXOGEN = ["load", "wind_onshore", "wind_offshore", "solar"]
# Merkmale aus dem Schweizer Preis fuer den Liefertag selbst
SCHWEIZ = ["preis_ch_heute", "preis_ch_heute_mittel", "aenderung_ch", "abstand_ch_gestern"]
JAHRE = 10            # Laenge der Trainingshistorie
HALBWERTSZEIT = 1.0   # Jahre
STREUUNG, MITTEL = "streuung_28d", "mittel_28d"  # Preise der letzten 28 Tage
HILFE = [STREUUNG, MITTEL]  # nur zum Umrechnen, kein Merkmal der Modelle
SPITZE = 2            # Preisspitze: mehr als 2 Streuungen ueber dem Mittel der letzten 28 Tage
AUSWERTUNGEN = [("Training bis Sep 2025, Test Okt-Dez 2025", "2025-10-01", "2025-12-31", None, "ergebnisse.csv"),
                ("Alle 4 Wochen neu trainiert, Test 2026", "2026-01-01", None, 28, "ergebnisse_2026.csv")]


def liefertag(index):
    """Deutscher Kalendertag zu einem UTC-Index."""
    return index.tz_localize("UTC").tz_convert("Europe/Berlin").tz_localize(None).normalize()


def _vortag(s, tag, stunde):
    """Wert zur gleichen Ortsstunde am Vortag und Mittel des Vortags. Luecken bis 2 Tage: letzter bekannter Tag."""
    m = s.groupby([tag, stunde]).mean().unstack().asfreq("D")
    m = m.interpolate(axis=1, limit=1, limit_area="inside").ffill(limit=2).shift(1)
    return m.stack(future_stack=True).reindex([tag, stunde]).values, m.mean(axis=1).reindex(tag).values


def preis_bei_aehnlicher_last(preis, residuallast, tag, tage=28, k=40):
    """Mittlerer Preis der `k` Stunden mit der aehnlichsten Residuallast in den `tage` Tagen vor dem Liefertag."""
    d, r, p = tag.values.astype("datetime64[D]"), residuallast.values, preis.values
    ergebnis = np.full(len(d), np.nan)
    tage_, von = np.unique(d, return_index=True)
    for t, a, b in zip(tage_, von, np.r_[von[1:], len(d)]):
        start = np.searchsorted(d, t - np.timedelta64(tage, "D"))
        R, P = r[start:a], p[start:a]
        ok = np.isfinite(R) & np.isfinite(P)
        if ok.sum() < 300:
            continue
        naechste = np.argpartition(np.abs(r[a:b, None] - R[ok]), k, axis=1)[:, :k]
        ergebnis[a:b] = P[ok][naechste].mean(axis=1)
    return np.where(np.isfinite(r), ergebnis, np.nan)


def arbeitsfrei(tag):
    """True fuer Wochenenden, bundesweite Feiertage, 24. und 31. Dezember."""
    feiertage = holidays.Germany(years=range(tag.year.min(), tag.year.max() + 1))
    tage = tag.unique()
    frei = [t.weekday() >= 5 or t.date() in feiertage or (t.month == 12 and t.day in (24, 31)) for t in tage]
    return pd.Series(frei, tage).reindex(tag).values


def aktueller_preis_bei_last(preis, residuallast, tag, halbwertszeit, tage=28, breite=3.0, gleiche_tagesart=1):
    """Gewichteter Preis bei aehnlicher Residuallast in den `tage` Tagen vor dem Liefertag.

    Das Gewicht halbiert sich alle `halbwertszeit` Tage, folgt also schnell einem neuen Preisniveau.
    breite: Glockenkurve ueber den Abstand der Residuallast in GW. gleiche_tagesart: Zusatzgewicht fuer
    freie Tage, wenn der Liefertag frei ist, und fuer Arbeitstage, wenn er ein Arbeitstag ist.
    """
    d, r, p, frei = tag.values.astype("datetime64[D]"), residuallast.values, preis.values, arbeitsfrei(tag)
    ergebnis = np.full(len(d), np.nan)
    tage_, von = np.unique(d, return_index=True)
    for t, a, b in zip(tage_, von, np.r_[von[1:], len(d)]):
        start = np.searchsorted(d, t - np.timedelta64(tage, "D"))
        ok = np.isfinite(r[start:a]) & np.isfinite(p[start:a])
        if ok.sum() < 300:
            continue
        alter = (t - d[start:a][ok]).astype(int)
        g = 0.5 ** (alter / halbwertszeit) * np.where(frei[start:a][ok] == frei[a], gleiche_tagesart, 1)
        g = g * (np.exp(-0.5 * ((r[a:b, None] - r[start:a][ok]) / breite) ** 2) + 1e-6)
        ergebnis[a:b] = (g * p[start:a][ok]).sum(axis=1) / g.sum(axis=1)
    return np.where(np.isfinite(r), ergebnis, np.nan)


def preisniveau(preis, X, tag):
    """Merkmale, die einen schnellen Wechsel des Preisniveaus zeigen (z. B. fallende Gaspreise)."""
    neu = pd.DataFrame(index=X.index)
    # Wie weit lagen die letzten 1, 3 und 7 Tage neben dem Preis, den die letzten 28 Tage erwarten liessen?
    abweichung = (preis - X["preis_aehnliche_last"]).groupby(tag).mean().asfreq("D")
    for n in (1, 3, 7):
        neu[f"niveau_{n}d"] = abweichung.rolling(n, min_periods=1).mean().ffill(limit=2).shift(1).reindex(tag).values
    rl = X["residuallast"]
    neu["aktuell_5d"] = aktueller_preis_bei_last(preis, rl, tag, 5)
    neu["aktuell_2d"] = aktueller_preis_bei_last(preis, rl, tag, 2)
    neu["aktuell_tagesart"] = aktueller_preis_bei_last(preis, rl, tag, 5, tage=60, gleiche_tagesart=6)
    # Mittel und Streuung der Stundenpreise in den letzten 28 Tagen (HILFE)
    t = preis.groupby(tag).agg(["mean", "var"]).asfreq("D")
    varianz = t["var"].rolling(28, min_periods=14).mean() + t["mean"].rolling(28, min_periods=14).var()
    neu[STREUUNG] = (varianz**0.5).ffill(limit=2).shift(1).reindex(tag).values
    neu[MITTEL] = t["mean"].rolling(28, min_periods=14).mean().ffill(limit=2).shift(1).reindex(tag).values
    return neu


def merkmale(preis, exo=None):
    """Eine Zeile je Stunde (UTC-Index). Zielstunden ohne Preis (NaN) sind erlaubt.

    exo: Tabelle mit den Prognosen (EXOGEN) und den Preisen der Nachbarlaender (NACHBARN).
    """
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

        # Verlauf der Residuallast: gegenueber gestern, Nachbarstunden, Spanne des Tages
        rl = X["residuallast"]
        X["rl_gestern"] = _vortag(rl, tag, stunde)[0]
        X["rl_aenderung"] = rl - X["rl_gestern"]
        X["rl_vorher"] = rl.shift(1)
        X["rl_nachher"] = rl.groupby(tag).shift(-1).fillna(rl)  # letzte Stunde: eigener Wert
        X["rl_max"], X["rl_min"] = rl.groupby(tag).transform("max"), rl.groupby(tag).transform("min")
        X["preis_aehnliche_last"] = preis_bei_aehnlicher_last(preis, rl, tag)
        for name in NACHBARN:
            X[f"{name}_d1"], X[f"{name}_mittel"] = _vortag(exo[name].reindex(preis.index), tag, stunde)
        ch = exo["preis_ch"].reindex(preis.index)
        X["preis_ch_heute"] = ch
        X["preis_ch_heute_mittel"] = ch.groupby(tag).transform("mean")
        X["aenderung_ch"] = ch - X["preis_ch_d1"]
        X["abstand_ch_gestern"] = X["preis_d1"] - X["preis_ch_d1"]
        X = X.join(preisniveau(preis, X, tag))
    return X


class LineareRegression:
    """Eine Ridge-Regression je Tagesstunde (leicht regularisierte lineare Regression)."""

    def fit(self, X, y, sample_weight):
        self.modelle = {
            h: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1, 3, 13))).fit(
                X[X["stunde"] == h].drop(columns=["stunde", *HILFE], errors="ignore"), y[X["stunde"] == h],
                ridgecv__sample_weight=sample_weight[X["stunde"] == h])
            for h in range(24)}
        return self

    def predict(self, X):
        p = pd.Series(np.nan, index=X.index)
        for h, g in X.groupby("stunde"):
            p[g.index] = self.modelle[h].predict(g.drop(columns=["stunde", *HILFE], errors="ignore"))
        return p.values


def xgboost_modell():
    # Feste Werte, bewusst nicht auf den Testzeitraum abgestimmt.
    return XGBRegressor(n_estimators=600, learning_rate=0.04, max_depth=6, min_child_weight=5,
                        subsample=0.8, colsample_bytree=0.8, objective="reg:absoluteerror",
                        random_state=0, n_jobs=-1)


class XGBoost(RegressorMixin, BaseEstimator):
    """XGBoost auf den Preis in €/MWh."""

    def fit(self, X, y, sample_weight):
        self.modell_ = xgboost_modell().fit(X.drop(columns=HILFE, errors="ignore"), y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.modell_.predict(X.drop(columns=HILFE, errors="ignore"))


class XGBoostRelativ(RegressorMixin, BaseEstimator):
    """XGBoost auf (Preis - aktuelles Niveau) / Streuung.

    Baeume koennen kein Preisniveau vorhersagen, das sie nie gesehen haben. Relativ zum aktuellen Niveau
    sehen sich Jahre mit 30 und mit 235 €/MWh aehnlich, das Gelernte bleibt also uebertragbar.
    """

    @staticmethod
    def _relativ(X):
        niveau, streuung = X["aktuell_5d"], X[STREUUNG].clip(lower=5)
        Z = X.drop(columns=HILFE).copy()
        for c in Z:
            if c.startswith(("preis_", "gestern_", "mittel_7d", "aktuell_")):
                Z[c] = (Z[c] - niveau) / streuung
            elif c.startswith("niveau_") or c in ("aenderung_ch", "abstand_ch_gestern"):
                Z[c] = Z[c] / streuung
        return Z, niveau, streuung

    def fit(self, X, y, sample_weight):
        Z, niveau, streuung = self._relativ(X)
        # Fehler zaehlen in €/MWh: Stunden mit grosser Streuung bekommen entsprechend mehr Gewicht
        self.modell_ = xgboost_modell().fit(Z, (y - niveau) / streuung,
                                            sample_weight=sample_weight * streuung / streuung.mean())
        return self

    def predict(self, X):
        Z, niveau, streuung = self._relativ(X)
        return self.modell_.predict(Z) * streuung.values + niveau.values


class XGBoostSpitzen(RegressorMixin, BaseEstimator):
    """Zwei relative Modelle, eins fuer normale Stunden und eins fuer Preisspitzen, gewichtet nach Risiko.

    Ein drittes Modell schaetzt am Vortag, wie wahrscheinlich eine Spitze ist. Bei 20 % Risiko zaehlt
    das Spitzenmodell 20 % und das normale Modell 80 %.
    """

    def fit(self, X, y, sample_weight):
        spitze = ((y - X[MITTEL]) / X[STREUUNG].clip(lower=5) > SPITZE).values
        self.mit_spitzen_ = spitze.sum() >= 50
        if self.mit_spitzen_:
            self.risiko_ = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, min_child_weight=5,
                                         subsample=0.8, colsample_bytree=0.8, random_state=0)
            self.risiko_.fit(XGBoostRelativ._relativ(X)[0], spitze.astype(int), sample_weight=sample_weight)
            self.spitzen_ = XGBoostRelativ().fit(X[spitze], y[spitze], sample_weight[spitze])
        self.normal_ = XGBoostRelativ().fit(X[~spitze], y[~spitze], sample_weight[~spitze])
        return self

    def spitzenrisiko(self, X):
        """Wahrscheinlichkeit einer Preisspitze je Stunde."""
        return self.risiko_.predict_proba(XGBoostRelativ._relativ(X)[0])[:, 1] if self.mit_spitzen_ else np.zeros(len(X))

    def predict(self, X):
        normal = self.normal_.predict(X)
        if not self.mit_spitzen_:
            return normal
        p = self.spitzenrisiko(X)
        return (1 - p) * normal + p * self.spitzen_.predict(X)


# Name: (Modell, Jahre Historie, Halbwertszeit)
MODELLE = {"Linear regression": (LineareRegression, JAHRE, HALBWERTSZEIT),
           "XGBoost (1 year)": (XGBoost, 1, None),
           "XGBoost": (XGBoost, JAHRE, HALBWERTSZEIT),
           "XGBoost (relative)": (XGBoostRelativ, JAHRE, HALBWERTSZEIT),
           "XGBoost (peaks)": (XGBoostSpitzen, JAHRE, HALBWERTSZEIT)}
# Hauptmodell: Mittelwert
MIX, MIX_AUS = "Mix", ["XGBoost", "XGBoost (relative)", "XGBoost (peaks)", "Linear regression"]


def trainieren(bauen, X, y, start, jahre=JAHRE, halbwertszeit=HALBWERTSZEIT):
    """Trainiert mit den letzten `jahre` Jahren vor dem Liefertag `start`."""
    start, tag = pd.Timestamp(start), liefertag(X.index)
    train = (tag < start) & (tag >= start - pd.DateOffset(years=jahre)) & X.notna().all(axis=1) & y.notna()
    alter = np.asarray((start - tag[train]).days) / 365
    gewicht = 0.5 ** (alter / halbwertszeit) if halbwertszeit else np.ones(train.sum())
    return bauen().fit(X[train], y[train], sample_weight=gewicht)


def auswerten(X, y, beginn, ende=None, schritt=None):
    """Prognosen fuer `beginn` bis `ende`. Ohne `schritt` einmal trainiert, sonst alle `schritt` Tage neu."""
    tag, ok = liefertag(X.index), X.notna().all(axis=1) & y.notna()
    beginn, ende = pd.Timestamp(beginn), pd.Timestamp(ende or tag.max())
    schritt = schritt or (ende - beginn).days + 1
    teile = []
    for start in pd.date_range(beginn, ende, freq=f"{schritt}D"):
        test = ok & (tag >= start) & (tag < start + pd.Timedelta(days=schritt)) & (tag <= ende)
        p = pd.DataFrame({"preis": y[test], "Baseline (24h)": X.loc[test, "preis_d1"]})
        for name, (bauen, jahre, halbwertszeit) in MODELLE.items():
            p[name] = trainieren(bauen, X, y, start, jahre, halbwertszeit).predict(X[test])
        p[MIX] = p[MIX_AUS].mean(axis=1)
        teile.append(p)
    return pd.concat(teile)


def kennzahlen(p):
    f = p.drop(columns="preis").sub(p["preis"], axis=0)
    t = pd.DataFrame({"MAE": f.abs().mean(), "RMSE": (f**2).mean() ** 0.5})
    t["MAE vs. Baseline"] = t["MAE"] / t.loc["Baseline (24h)", "MAE"] - 1
    return t


def wichtigkeit(X, y, beginn, ende):
    """Permutationswichtigkeit: Anstieg des Test-MAE, wenn ein Merkmal zufaellig gemischt wird."""
    tag = liefertag(X.index)
    test = (tag >= beginn) & (tag <= ende)
    r = permutation_importance(trainieren(XGBoost, X, y, beginn), X[test], y[test],
                               scoring="neg_mean_absolute_error", n_repeats=3, random_state=0)
    return pd.Series(r.importances_mean, X.columns).sort_values(ascending=False)


def grafik(p, titel, datei="prognose_vergleich.png"):
    import matplotlib.pyplot as plt

    farben = {"Baseline (24h)": "#a3a3a3", "Linear regression": "#d97706", "XGBoost (1 year)": "#9bb7d4", "XGBoost": "#1f4e79",
              "XGBoost (relative)": "#7c5cbf", "XGBoost (peaks)": "#c2417a", MIX: "#1baf7a"}
    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 7.5), height_ratios=[3, 2])
    woche = p[p.index >= p.index.max() - pd.Timedelta(days=14)]
    a.plot(woche.index, woche["preis"], color="black", lw=1.8, label="Actual price")
    for name in ("Linear regression", "XGBoost", MIX):
        a.plot(woche.index, woche[name], color=farben[name], lw=1.3, label=name)
    a.set_title(f"Last two weeks of the test, {titel}", loc="left")
    a.set_ylabel("€/MWh")
    a.margins(x=0)
    f = p.drop(columns="preis").sub(p["preis"], axis=0).abs()
    monat = f.groupby(f.index.tz_localize("UTC").tz_convert("Europe/Berlin").strftime("%Y-%m")).mean()
    monat.plot.bar(ax=b, color=[farben[c] for c in monat], width=0.8, rot=0)
    b.set_title("MAE per month", loc="left")
    b.set_ylabel("€/MWh")
    b.set_xlabel("")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, ncol=7, fontsize=9, loc="upper left")
        ax.set_ylim(top=ax.get_ylim()[1] * 1.15)
    fig.tight_layout()
    fig.savefig(datei, dpi=150)


if __name__ == "__main__":
    mit_indikatoren = "--indikatoren" in sys.argv
    df = lade_historie()
    y, X = df["preis"], merkmale(df["preis"], df)
    if mit_indikatoren:
        from indikatoren import lade_indikatoren, zusatzmerkmale
        X = zusatzmerkmale(X, df, lade_indikatoren(), liefertag(X.index))
    for titel, beginn, ende, schritt, datei in AUSWERTUNGEN:
        p = auswerten(X, y, beginn, ende, schritt)
        print(f"\n{titel} ({len(p)} Stunden)")
        print(kennzahlen(p).to_string(formatters={"MAE vs. Baseline": "{:+.0%}".format},
                                      float_format="{:.1f}".format), flush=True)
        if not mit_indikatoren:
            p.round(2).to_csv(datei)
    if mit_indikatoren:
        raise SystemExit
    grafik(p, "2026, retrained every 4 weeks")
    print("\nWichtigste Merkmale XGBoost, Okt-Dez 2025 (Anstieg des MAE in €/MWh):")
    print(wichtigkeit(X, y, *AUSWERTUNGEN[0][1:3]).head(8).round(1).to_string())
