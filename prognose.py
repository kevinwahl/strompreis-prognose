"""Prognose der stuendlichen Day-Ahead-Preise fuer morgen (oder --tag JJJJ-MM-TT).

    python prognose.py

Laedt die neuesten Daten, trainiert die vier Modelle der Mischung mit 10 Jahren Historie
und schreibt den Mittelwert ihrer Prognosen in prognose_<tag>.csv.
"""
import argparse

import pandas as pd

from daten import WETTER, aktuelle_historie
from modell import EXOGEN, MIX_AUS, MODELLE, SCHWEIZ, liefertag, merkmale, trainieren


def mit_ersatz(exo, tag):
    """Fehlen offizielle Wind- oder Solarprognosen fuer den Liefertag, springt das Wettermodell GFS ein.

    Gibt die ergaenzte Tabelle und die Quelle fuer den Liefertag zurueck. Auch die zwei Tage davor werden
    gefuellt, denn das Modell vergleicht mit dem Vortag. Offizielle Werte werden nie ersetzt.
    """
    tag = pd.Timestamp(tag)
    lt = liefertag(exo.index)
    fenster = exo[(lt >= tag - pd.Timedelta(days=2)) & (lt <= tag)]
    tage = liefertag(fenster.index[fenster[WETTER].isna().any(axis=1)]).unique()
    last = exo.loc[lt == tag, "load"]
    if not len(tage) or not len(last) or last.isna().any():
        return exo, "offiziell"  # ohne Lastprognose hilft auch GFS nicht, prognose() meldet das
    print(f"Hinweis: Offizielle Wind-/Solarprognosen fehlen noch ({', '.join(f'{t:%d.%m.}' for t in tage)}), "
          "Ersatz aus dem Wettermodell GFS.")
    from gfs import ersatzprognose
    exo = exo.copy()
    exo[WETTER] = exo[WETTER].fillna(ersatzprognose(tage, exo))
    return exo, "GFS" if tag in tage else "offiziell"


def prognose(preis, exo, tag, indikatoren=None):
    """Preise fuer den Liefertag `tag`; genutzt werden nur Preise vor diesem Tag."""
    tag = pd.Timestamp(tag)
    grenzen = pd.DatetimeIndex([tag, tag + pd.Timedelta(days=1)]).tz_localize("Europe/Berlin")
    a, b = grenzen.tz_convert("UTC").tz_localize(None)
    ziel = pd.date_range(a, b, freq="1h", inclusive="left", name="zeit")

    bekannt = preis[preis.index < a]
    X = merkmale(pd.concat([bekannt, pd.Series(float("nan"), index=ziel)]).rename("preis"), exo)
    if indikatoren is not None:
        from indikatoren import zusatzmerkmale
        X = zusatzmerkmale(X, exo, indikatoren, liefertag(X.index))
    if exo["preis_ch"].reindex(ziel).isna().any():
        print("Hinweis: Schweizer Preise fuer den Liefertag fehlen noch (ab etwa 11:10 Uhr), Prognose ohne sie.")
        X = X.drop(columns=SCHWEIZ)
    X_ziel = X.loc[ziel]
    fehlt = [c for c in EXOGEN if exo[c].reindex(ziel).isna().any()]
    if fehlt:
        raise SystemExit(f"Fuer {tag:%Y-%m-%d} fehlen noch die Prognosen: {', '.join(fehlt)}. "
                         "Sie erscheinen meist am Abend vorher.")
    fehlt = X_ziel.columns[X_ziel.isna().any()].tolist()
    if fehlt:
        raise SystemExit(f"Fuer {tag:%Y-%m-%d} fehlen noch Daten: {', '.join(fehlt)}")
    y = bekannt.reindex(X.index)
    p = sum(trainieren(MODELLE[m][0], X, y, tag).predict(X_ziel).astype(float) for m in MIX_AUS) / len(MIX_AUS)
    lokal = ziel.tz_localize("UTC").tz_convert("Europe/Berlin").rename("zeit_lokal")
    return pd.Series(p, index=lokal, name="prognose_eur_mwh").round(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    heute = pd.Timestamp.now("Europe/Berlin").tz_localize(None).normalize()
    p.add_argument("--tag", type=pd.Timestamp, default=heute + pd.Timedelta(days=1))
    p.add_argument("--indikatoren", action="store_true", help="Zusatz-Indikatoren nutzen (siehe indikatoren.py)")
    args = p.parse_args()
    tag = args.tag
    df = aktuelle_historie(preise_bis=tag - pd.Timedelta(days=1), prognosen_bis=tag)
    df, _ = mit_ersatz(df, tag)
    ind = None
    if args.indikatoren:
        from indikatoren import aktuelle_indikatoren
        ind = aktuelle_indikatoren(tag)
    y = prognose(df["preis"].dropna(), df, tag, ind)
    y.to_csv(f"prognose_{tag:%Y-%m-%d}.csv")
    print(y.to_string())
    print(f"\nMittel {y.mean():.1f} €/MWh, guenstigste Stunde {y.idxmin():%H} Uhr, teuerste {y.idxmax():%H} Uhr")
