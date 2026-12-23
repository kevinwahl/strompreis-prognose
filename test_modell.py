"""python -m pytest test_modell.py"""
import numpy as np
import pandas as pd

from modell import EXOGEN, lade_csv, merkmale
from prognose import prognose


def test_kein_blick_in_die_zukunft():
    """Preise ab Liefertag duerfen die Merkmale des Liefertags nicht veraendern."""
    preis, _ = lade_csv()
    for tag in ("2025-03-30", "2025-03-31", "2025-07-15", "2025-10-26", "2025-10-27"):
        a = pd.Timestamp(tag, tz="Europe/Berlin").tz_convert("UTC").tz_localize(None)
        ziel = (preis.index >= a) & (preis.index < a + pd.Timedelta(hours=23))
        ohne = preis.where(preis.index < a)
        pd.testing.assert_frame_equal(merkmale(preis)[ziel], merkmale(ohne)[ziel])


def test_verzoegerung_in_ortszeit():
    preis, _ = lade_csv()
    X = merkmale(preis)
    # normaler Tag: 24 h zurueck; nach der Umstellung auf Sommerzeit: gleiche Ortsstunde = 23 h zurueck
    assert X.loc["2025-07-15 10:00", "preis_d1"] == preis["2025-07-14 10:00"]
    assert X.loc["2025-03-30 10:00", "preis_d1"] == preis["2025-03-29 11:00"]


def test_prognose_hat_alle_stunden():
    """Kuenstliche Einspeisedaten, prueft nur den Ablauf (23, 24 und 25 Stunden)."""
    preis, _ = lade_csv()
    exo = pd.DataFrame(np.random.default_rng(0).uniform(1e3, 5e4, (len(preis), 4)), preis.index, EXOGEN)
    for tag, n in (("2025-03-30", 23), ("2025-07-15", 24), ("2025-10-26", 25)):
        p = prognose(preis, exo, tag)
        assert len(p) == n and p.notna().all()
