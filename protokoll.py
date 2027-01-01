"""Taegliches Protokoll: Prognose fuer morgen speichern, danach mit den echten Preisen vergleichen.

    python protokoll.py        # einmal am Tag, abends

Haengt die Prognose fuer morgen an protokoll.csv an, traegt fehlende echte Preise nach und zeigt
den Fehler je Tag. Eine gespeicherte Prognose wird nie ueberschrieben, sonst waere der Vergleich nicht ehrlich.

Achtung: Abends steht der Preis fuer morgen schon fest (Auktion 12 Uhr). Das Modell nutzt ihn nicht,
aber zum Handeln kaeme die Prognose zu spaet. Frueher fehlen die Wind- und Solarprognosen.
Fehlen diese auch abends noch, rechnet das Programm mit dem Wettermodell GFS (Spalte "wetter").
"""
from pathlib import Path

import pandas as pd

from daten import SMARD_DE, aktuelle_historie, lade_smard
from modell import liefertag
from prognose import mit_ersatz, prognose

DATEI = "protokoll.csv"
SPALTEN = ["liefertag", "erstellt", "prognose", "baseline", "preis", "wetter"]


def lies():
    if not Path(DATEI).exists():
        return pd.DataFrame(columns=SPALTEN, index=pd.DatetimeIndex([], name="zeit"))
    return pd.read_csv(DATEI, parse_dates=["zeit"], index_col="zeit")


def ergaenze_prognose(log, tag, jetzt):
    """Neue Zeilen fuer den Liefertag `tag` (Index in UTC). Vorhandene Tage bleiben unveraendert."""
    if f"{tag:%Y-%m-%d}" in set(log["liefertag"]):
        return log
    df = aktuelle_historie(preise_bis=tag - pd.Timedelta(days=1), prognosen_bis=tag)
    df, wetter = mit_ersatz(df, tag)
    p = prognose(df["preis"].dropna(), df, tag)
    zeit = p.index.tz_convert("UTC").tz_localize(None)
    gestern = df["preis"][liefertag(df.index) == tag - pd.Timedelta(days=1)]
    stunde = gestern.index.tz_localize("UTC").tz_convert("Europe/Berlin").hour
    gestern = gestern.groupby(stunde).mean().reindex(range(24)).interpolate()  # gleiche Ortsstunde
    neu = pd.DataFrame({"liefertag": f"{tag:%Y-%m-%d}", "erstellt": f"{jetzt:%Y-%m-%d %H:%M}", "prognose": p.values,
                        "baseline": gestern.reindex(p.index.hour).values, "preis": float("nan"),
                        "wetter": wetter}, index=zeit)
    return (pd.concat([log, neu]) if len(log) else neu).rename_axis("zeit")


def ergaenze_preise(log):
    """Traegt veroeffentlichte Day-Ahead-Preise nach."""
    offen = log.index[log["preis"].isna()]
    if len(offen):
        tage = log.loc[offen, "liefertag"]
        log["preis"] = log["preis"].fillna(lade_smard(tage.min(), tage.max(), {"preis": SMARD_DE["preis"]})["preis"])
    return log


def fehler_je_tag(log):
    """Mittlerer Fehler je Liefertag in €/MWh und als Anteil der Baseline."""
    d = log.dropna(subset=["preis"])
    t = pd.DataFrame({"Preis": d["preis"], "Prognose": d["prognose"], "Fehler": (d["prognose"] - d["preis"]).abs(),
                      "Baseline": (d["baseline"] - d["preis"]).abs()}).groupby(d["liefertag"]).mean()
    return t.assign(Anteil=t["Fehler"] / t["Baseline"])


if __name__ == "__main__":
    jetzt = pd.Timestamp.now("Europe/Berlin").tz_localize(None)
    log = ergaenze_preise(lies())
    try:
        log = ergaenze_preise(ergaenze_prognose(log, jetzt.normalize() + pd.Timedelta(days=1), jetzt))
    except SystemExit as e:  # Prognosen noch nicht veroeffentlicht oder Quelle gestoert
        print(e)
    log.round(2).to_csv(DATEI)
    t = fehler_je_tag(log)
    if len(t):
        print(t.tail(14).to_string(float_format="{:.1f}".format, formatters={"Anteil": "{:.0%}".format}))
        print(f"\nAlle {len(t)} Tage: Fehler {t['Fehler'].mean():.1f}, Baseline {t['Baseline'].mean():.1f} €/MWh "
              f"= {t['Fehler'].mean() / t['Baseline'].mean():.0%} (Ziel: unter 35%)")
