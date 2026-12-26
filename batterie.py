"""Batterie-Einsatzplanung auf Basis der Preisprognose (Standard: 1 MW / 2 MWh).

    python modell.py      # zuerst: erzeugt die Prognosen
    python batterie.py    # Erloese vergleichen, schreibt batterie_vergleich.png

Fuer jeden Liefertag wird der Fahrplan gesucht, der mit den *prognostizierten* Preisen am
meisten verdient. Abgerechnet wird mit den *echten* Preisen. Obergrenze ist die perfekte
Voraussicht (Planung direkt mit den echten Preisen).

Annahmen: Die Batterie ist zu Beginn und Ende jedes Tages leer, beeinflusst den Preis nicht
und handelt nur am Day-Ahead-Markt. Verschleiss, Netzentgelte und Gebuehren fehlen.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from modell import AUSWERTUNGEN, MIX

LEISTUNG = 1.0        # MW, netzseitig
KAPAZITAET = 2.0      # MWh
WIRKUNGSGRAD = 0.90   # Hin- und Rueckweg zusammen, je zur Haelfte auf Laden und Entladen verteilt

PERFEKT = "Perfect foresight"
ZEITRAEUME = {titel: datei for titel, *_, datei in AUSWERTUNGEN}


def fahrplan(preise, leistung=LEISTUNG, kapazitaet=KAPAZITAET, wirkungsgrad=WIRKUNGSGRAD):
    """Optimaler Tagesfahrplan fuer stuendliche Preise. Ergebnis in MW: + entladen, - laden."""
    preise = np.asarray(preise, float)
    n, eta = len(preise), np.sqrt(wirkungsgrad)
    eins, null = np.eye(n), np.zeros((n, n))
    summe = np.tril(np.ones((n, n)))
    # Variablen: laden[n], entladen[n], laedt[n] (0/1). Das 0/1 verhindert gleichzeitiges Laden
    # und Entladen, was sich bei negativen Preisen sonst scheinbar lohnen wuerde.
    stand_unten = np.zeros(n)
    stand_oben = np.full(n, kapazitaet)
    stand_oben[-1] = 0  # abends leer
    r = milp(c=np.r_[preise, -preise, np.zeros(n)],
             integrality=np.r_[np.zeros(2 * n), np.ones(n)],
             bounds=Bounds(0, np.r_[np.full(2 * n, leistung), np.ones(n)]),
             constraints=[
                 LinearConstraint(np.hstack([eta * summe, -summe / eta, null]), stand_unten, stand_oben),
                 LinearConstraint(np.hstack([eins, null, -leistung * eins]), -np.inf, 0),
                 LinearConstraint(np.hstack([null, eins, leistung * eins]), -np.inf, leistung)])
    if not r.success:
        raise RuntimeError(f"Kein Fahrplan gefunden: {r.message}")
    return r.x[n:2 * n] - r.x[:n]


def simulieren(p):
    """Fahrplaene je Strategie (MW) fuer alle Tage in `p` (Spalte 'preis' = echte Preise)."""
    tag = p.index.tz_localize("UTC").tz_convert("Europe/Berlin").date
    plan = p.rename(columns={"preis": PERFEKT})
    return plan.groupby(tag, group_keys=False).apply(lambda g: g.apply(fahrplan))


def auswertung(p, plaene):
    tage = len(p) / 24
    t = pd.DataFrame({"Erloes": plaene.mul(p["preis"], axis=0).sum()})
    t["Erloes_je_Tag"] = t["Erloes"] / tage
    t["Anteil_perfekt"] = t["Erloes"] / t.loc[PERFEKT, "Erloes"]
    t["Zyklen_je_Tag"] = plaene.clip(lower=0).sum() / np.sqrt(WIRKUNGSGRAD) / KAPAZITAET / tage
    return t.sort_values("Erloes")


def grafik(p, plaene, t, datei="batterie_vergleich.png"):
    import matplotlib.pyplot as plt

    # Farben wie in modell.py: jede Prognose hat ueberall dieselbe Farbe
    farben = {MIX: "#1baf7a", "XGBoost": "#1f4e79", "XGBoost (relative)": "#7c5cbf", "XGBoost (peaks)": "#c2417a", "XGBoost (1 year)": "#9bb7d4", "Linear regression": "#d97706", "Baseline (24h)": "#a3a3a3", PERFEKT: "black"}
    gruen, grau, text = farben[MIX], "#a3a3a3", "#52514e"
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(10, 9), height_ratios=[2, 2, 1.2])

    a.barh(t.index, t["Erloes_je_Tag"], height=0.55,
           color=[farben[i] for i in t.index])
    for i, z in enumerate(t.itertuples()):
        a.text(z.Erloes_je_Tag, i, f"  {z.Erloes_je_Tag:.0f} €  ({z.Anteil_perfekt:.0%})", va="center", color=text)
    a.set_xlim(0, t["Erloes_je_Tag"].max() * 1.18)
    a.set_title("Average battery revenue per day, October-December 2025\n(1 MW / 2 MWh, share of perfect foresight)",
                loc="left")
    a.set_xticks([])
    a.spines["bottom"].set_visible(False)

    # Beispieltag: Erloes des Mix am naechsten am Median, also weder Glanz- noch Pechtag
    lokal = p.index.tz_localize("UTC").tz_convert("Europe/Berlin")
    je_tag = (plaene[MIX] * p["preis"]).groupby(lokal.date).sum()
    tag = (je_tag - je_tag.median()).abs().idxmin()
    d = lokal.date == tag
    x = np.arange(d.sum())
    b.step(x, p.loc[d, "preis"], where="mid", color="black", lw=2, label="Actual price")
    b.step(x, p.loc[d, MIX], where="mid", color=gruen, lw=2, label="Forecast (mix)")
    b.set_title(f"A typical day ({tag}): plan made with the forecast, paid at the actual price", loc="left")
    b.set_ylabel("€/MWh")
    plan = plaene.loc[d, MIX].values
    c.bar(x, plan.clip(min=0), width=0.8, color="#1f4e79", label="Discharge (sell)")
    c.bar(x, plan.clip(max=0), width=0.8, color="#9bb7d4", label="Charge (buy)")
    c.axhline(0, color=grau, lw=0.8)
    c.set_ylabel("MW")
    c.set_ylim(-1.15, 1.15)
    c.set_xlabel("Hour (local time)")
    for ax in (b, c):
        ax.set_xlim(-0.5, len(x) - 0.5)
        ax.set_xticks(x[::3], lokal[d].strftime("%H")[::3])
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    for ax in (a, b, c):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(datei, dpi=150)


if __name__ == "__main__":
    for titel, datei in ZEITRAEUME.items():
        if not Path(datei).exists():
            raise SystemExit(f"{datei} fehlt, zuerst 'python modell.py' ausfuehren.")
        p = pd.read_csv(datei, parse_dates=["zeit"], index_col="zeit")
        plaene = simulieren(p)
        t = auswertung(p, plaene)
        print(f"\n{titel} ({len(p)} Stunden), {LEISTUNG:g} MW / {KAPAZITAET:g} MWh")
        print(t.iloc[::-1].to_string(formatters={
            "Erloes": "{:,.0f} €".format, "Erloes_je_Tag": "{:.0f} €".format,
            "Anteil_perfekt": "{:.1%}".format, "Zyklen_je_Tag": "{:.2f}".format}))
        if datei == "ergebnisse.csv":
            grafik(p, plaene, t)
