"""Prognose der stuendlichen Day-Ahead-Preise fuer morgen (oder --tag JJJJ-MM-TT).

    python prognose.py

Laedt die neuesten Daten, trainiert XGBoost mit 10 Jahren Historie und schreibt prognose_<tag>.csv.
"""
import argparse

import pandas as pd

from daten import aktuelle_historie
from modell import EXOGEN, merkmale, trainieren, xgboost_modell


def prognose(preis, exo, tag):
    """Preise fuer den Liefertag `tag`; genutzt werden nur Preise vor diesem Tag."""
    tag = pd.Timestamp(tag)
    grenzen = pd.DatetimeIndex([tag, tag + pd.Timedelta(days=1)]).tz_localize("Europe/Berlin")
    a, b = grenzen.tz_convert("UTC").tz_localize(None)
    ziel = pd.date_range(a, b, freq="1h", inclusive="left", name="zeit")

    bekannt = preis[preis.index < a]
    X = merkmale(pd.concat([bekannt, pd.Series(float("nan"), index=ziel)]).rename("preis"), exo)
    X_ziel = X.loc[ziel]
    fehlt = [c for c in EXOGEN if exo[c].reindex(ziel).isna().any()]
    if fehlt:
        raise SystemExit(f"Fuer {tag:%Y-%m-%d} fehlen noch die Prognosen: {', '.join(fehlt)}. "
                         "Sie erscheinen meist am Abend vorher.")
    fehlt = X_ziel.columns[X_ziel.isna().any()].tolist()
    if fehlt:
        raise SystemExit(f"Fuer {tag:%Y-%m-%d} fehlen noch Daten: {', '.join(fehlt)}")
    p = trainieren(xgboost_modell, X, bekannt.reindex(X.index), tag).predict(X_ziel).astype(float)
    lokal = ziel.tz_localize("UTC").tz_convert("Europe/Berlin").rename("zeit_lokal")
    return pd.Series(p, index=lokal, name="prognose_eur_mwh").round(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    heute = pd.Timestamp.now("Europe/Berlin").tz_localize(None).normalize()
    p.add_argument("--tag", type=pd.Timestamp, default=heute + pd.Timedelta(days=1))
    tag = p.parse_args().tag
    df = aktuelle_historie(preise_bis=tag - pd.Timedelta(days=1), prognosen_bis=tag)
    y = prognose(df["preis"].dropna(), df, tag)
    y.to_csv(f"prognose_{tag:%Y-%m-%d}.csv")
    print(y.to_string())
    print(f"\nMittel {y.mean():.1f} €/MWh, guenstigste Stunde {y.idxmin():%H} Uhr, teuerste {y.idxmax():%H} Uhr")
