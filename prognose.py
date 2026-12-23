"""Prognose der stuendlichen Day-Ahead-Preise fuer morgen (oder --tag JJJJ-MM-TT).

    python prognose.py

Laedt die letzten 365 Tage, trainiert XGBoost und schreibt prognose_<tag>.csv.
"""
import argparse

import pandas as pd

from daten import lade_preise, lade_prognosen
from modell import merkmale, xgboost_modell


def prognose(preis, exo, tag):
    """Preise fuer den Liefertag `tag`; genutzt werden nur Preise vor diesem Tag."""
    tag = pd.Timestamp(tag)
    grenzen = pd.DatetimeIndex([tag, tag + pd.Timedelta(days=1)]).tz_localize("Europe/Berlin")
    a, b = grenzen.tz_convert("UTC").tz_localize(None)
    ziel = pd.date_range(a, b, freq="1h", inclusive="left", name="zeit")

    bekannt = preis[preis.index < a]
    X = merkmale(pd.concat([bekannt, pd.Series(float("nan"), index=ziel)]).rename("preis"), exo)
    X_ziel = X.loc[ziel]
    fehlt = X_ziel.columns[X_ziel.isna().any()].tolist()
    if fehlt:
        raise SystemExit(f"Fuer {tag:%Y-%m-%d} fehlen noch Daten: {', '.join(fehlt)}")
    ok = X.notna().all(axis=1) & (X.index < a) & bekannt.reindex(X.index).notna()
    p = xgboost_modell().fit(X[ok], bekannt[X.index[ok]]).predict(X_ziel).astype(float)
    lokal = ziel.tz_localize("UTC").tz_convert("Europe/Berlin").rename("zeit_lokal")
    return pd.Series(p, index=lokal, name="prognose_eur_mwh").round(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    heute = pd.Timestamp.now("Europe/Berlin").tz_localize(None).normalize()
    p.add_argument("--tag", type=pd.Timestamp, default=heute + pd.Timedelta(days=1))
    tag = p.parse_args().tag
    start = f"{tag - pd.Timedelta(days=365):%Y-%m-%d}"
    y = prognose(lade_preise(start, f"{tag - pd.Timedelta(days=1):%Y-%m-%d}"),
                 lade_prognosen(start, f"{tag:%Y-%m-%d}"), tag)
    y.to_csv(f"prognose_{tag:%Y-%m-%d}.csv")
    print(y.to_string())
    print(f"\nMittel {y.mean():.1f} €/MWh, guenstigste Stunde {y.idxmin():%H} Uhr, teuerste {y.idxmax():%H} Uhr")
