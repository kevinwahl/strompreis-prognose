"""python -m pytest test_modell.py"""
import numpy as np
import pandas as pd

import daten
from daten import lade_historie
from modell import EXOGEN, merkmale, trainieren
from prognose import prognose


def lade_2025():
    return lade_historie().loc["2025"]


def test_kein_blick_in_die_zukunft():
    """Preise ab Liefertag duerfen die Merkmale des Liefertags nicht veraendern."""
    preis = lade_2025()["preis"]
    for tag in ("2025-03-30", "2025-03-31", "2025-07-15", "2025-10-26", "2025-10-27"):
        a = pd.Timestamp(tag, tz="Europe/Berlin").tz_convert("UTC").tz_localize(None)
        ziel = (preis.index >= a) & (preis.index < a + pd.Timedelta(hours=23))
        ohne = preis.where(preis.index < a)
        pd.testing.assert_frame_equal(merkmale(preis)[ziel], merkmale(ohne)[ziel])


def test_verzoegerung_in_ortszeit():
    preis = lade_2025()["preis"]
    X = merkmale(preis)
    # normaler Tag: 24 h zurueck; nach der Umstellung auf Sommerzeit: gleiche Ortsstunde = 23 h zurueck
    assert X.loc["2025-07-15 10:00", "preis_d1"] == preis["2025-07-14 10:00"]
    assert X.loc["2025-03-30 10:00", "preis_d1"] == preis["2025-03-29 11:00"]


def test_prognose_hat_alle_stunden():
    """Tage mit 23, 24 und 25 Stunden."""
    df = lade_2025()
    for tag, n in (("2025-03-30", 23), ("2025-07-15", 24), ("2025-10-26", 25)):
        p = prognose(df["preis"], df[EXOGEN], tag)
        assert len(p) == n and p.notna().all()


def test_training_nur_mit_frueheren_tagen_und_neuere_zaehlen_mehr():
    class Merker:
        def fit(self, X, y, sample_weight):
            self.index, self.gewicht = X.index, sample_weight
            return self

    df = lade_historie()
    m = trainieren(Merker, merkmale(df["preis"], df[EXOGEN]), df["preis"], "2026-06-01")
    assert m.index.max() == pd.Timestamp("2026-05-31 21:00")  # 23 Uhr Ortszeit
    assert m.index.min() >= pd.Timestamp("2016-05-31 22:00")  # 10 Jahre
    assert (np.diff(m.gewicht) >= 0).all()
    assert np.isclose(m.gewicht[-24 * 365 - 1] / m.gewicht[-1], 0.5, atol=0.01)


def test_historie_wird_nahtlos_ergaenzt(monkeypatch):
    """Ohne Internet: die API wird durch gespeicherte Werte ersetzt."""
    # Fixed end date, so the test still passes after daten.py has added newer days.
    voll = lade_historie().loc[:"2026-12-23 22:00"]

    def ausschnitt(start, end):
        a, b = (pd.Timestamp(t).tz_localize("Europe/Berlin").tz_convert("UTC").tz_localize(None)
                for t in (start, pd.Timestamp(end) + pd.Timedelta(days=1)))
        return voll[(voll.index >= a) & (voll.index < b)]

    gekuerzt = voll[voll.index < "2026-12-20 23:00"]  # gespeichert bis einschliesslich 20.12.
    monkeypatch.setattr(daten, "lade_historie", lambda: gekuerzt)
    monkeypatch.setattr(daten, "lade_preise", lambda a, b: ausschnitt(a, b)["preis"])
    monkeypatch.setattr(daten, "lade_prognosen", lambda a, b: ausschnitt(a, b)[EXOGEN])

    df = daten.aktuelle_historie(preise_bis="2026-12-22", prognosen_bis="2026-12-23")
    pd.testing.assert_frame_equal(df[EXOGEN], voll[EXOGEN], check_freq=False)
    assert df["preis"].isna().sum() == 24  # Zieltag hat noch keinen Preis
    p = prognose(df["preis"].dropna(), df[EXOGEN], "2026-12-23")
    assert len(p) == 24 and p.notna().all()
