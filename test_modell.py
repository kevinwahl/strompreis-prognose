"""python -m pytest test_modell.py"""
import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

import daten
import gfs
import protokoll
from daten import NACHBARN, lade_historie
from indikatoren import lade_indikatoren, zusatzmerkmale
from modell import EXOGEN, XGBoostSpitzen, liefertag, merkmale, trainieren
from prognose import mit_ersatz, prognose


def lade_2025():
    return lade_historie().loc["2025"]


def test_kein_blick_in_die_zukunft():
    """Preise ab Liefertag duerfen die Merkmale des Liefertags nicht veraendern.

    Ausnahme: Schweizer Preise fuer den Liefertag, sie stehen vor der deutschen Auktion fest.
    """
    df = lade_2025()
    preise = ["preis", *(n for n in NACHBARN if n != "preis_ch")]
    for tag in ("2025-03-30", "2025-03-31", "2025-07-15", "2025-10-26", "2025-10-27"):
        a = pd.Timestamp(tag, tz="Europe/Berlin").tz_convert("UTC").tz_localize(None)
        ziel = (df.index >= a) & (df.index < a + pd.Timedelta(hours=23))
        ohne = df.copy()
        ohne.loc[df.index >= a, preise] = np.nan
        ohne.loc[liefertag(df.index) > pd.Timestamp(tag), "preis_ch"] = np.nan
        X = merkmale(df["preis"], df)[ziel]
        assert X.notna().all(axis=None)
        pd.testing.assert_frame_equal(X, merkmale(ohne["preis"], ohne)[ziel])


def test_neue_merkmale_von_hand():
    df = lade_2025()
    X = merkmale(df["preis"], df)
    t, gestern = "2025-07-15 10:00", "2025-07-14 10:00"
    assert X.loc[t, "preis_fr_d1"] == df.loc[gestern, "preis_fr"]
    assert np.isclose(X.loc[t, "rl_aenderung"], X.loc[t, "residuallast"] - X.loc[gestern, "residuallast"])
    assert X.loc[t, "preis_ch_heute"] == df.loc[t, "preis_ch"]
    assert np.isclose(X.loc[t, "aenderung_ch"], df.loc[t, "preis_ch"] - df.loc[gestern, "preis_ch"])
    assert X.loc[t, "rl_nachher"] == X.loc["2025-07-15 11:00", "residuallast"]
    # 28 Tage vor dem Liefertag (Beginn 22 Uhr UTC), die 40 aehnlichsten Stunden
    vorher = (X.index >= "2025-06-16 22:00") & (X.index < "2025-07-14 22:00")
    abstand = (X.loc[vorher, "residuallast"] - X.loc[t, "residuallast"]).abs()
    assert np.isclose(X.loc[t, "preis_aehnliche_last"], df["preis"][abstand.nsmallest(40).index].mean())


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
        p = prognose(df["preis"], df, tag)
        assert len(p) == n and p.notna().all()


def test_prognose_ohne_schweizer_preise(capsys):
    """Vor 11:10 Uhr fehlen die Schweizer Preise, die Prognose muss trotzdem laufen."""
    df = lade_2025()
    df.loc[liefertag(df.index) >= pd.Timestamp("2025-07-15"), "preis_ch"] = np.nan
    p = prognose(df["preis"], df, "2025-07-15")
    assert len(p) == 24 and p.notna().all() and "ohne sie" in capsys.readouterr().out


def test_training_nur_mit_frueheren_tagen_und_neuere_zaehlen_mehr():
    class Merker:
        def fit(self, X, y, sample_weight):
            self.index, self.gewicht = X.index, sample_weight
            return self

    df = lade_historie()
    m = trainieren(Merker, merkmale(df["preis"], df), df["preis"], "2026-06-01")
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
    monkeypatch.setattr(daten, "lade_nachbarn", lambda a, b, ch: pd.concat(
        [ausschnitt(a, b)[["preis_fr", "preis_no2"]], ausschnitt(a, ch)["preis_ch"]], axis=1))

    df = daten.aktuelle_historie(preise_bis="2026-12-22", prognosen_bis="2026-12-23")
    pd.testing.assert_frame_equal(df[EXOGEN], voll[EXOGEN], check_freq=False)
    assert df["preis"].isna().sum() == 24  # Zieltag hat noch keinen Preis
    p = prognose(df["preis"].dropna(), df, "2026-12-23")
    assert len(p) == 24 and p.notna().all()


def test_smard_springt_bei_ausfall_ein(monkeypatch):
    """Ohne Internet: Energy-Charts antwortet mit 503, SMARD liefert gespeicherte Werte."""
    voll = lade_historie().loc[:"2026-12-23 22:00"]
    spalte = {nr: name for name, nr in {**daten.SMARD_DE, **NACHBARN}.items()}
    montag = pd.Timestamp("2026-12-20 23:00")

    class Antwort:
        def __init__(self, status, inhalt=None):
            self.status_code, self.ok, self.inhalt = status, status == 200, inhalt

        def json(self):
            return self.inhalt

    def get(url, params=None, timeout=None):
        if url.startswith(daten.API):
            return Antwort(503)
        ms = int(montag.timestamp() * 1000)
        if url.endswith("index_hour.json"):
            return Antwort(200, {"timestamps": [ms]})
        s = voll.loc[montag:, spalte[int(url.split("/")[-3])]]
        werte = [[ms + i * 3_600_000, v] for i, v in enumerate(s)]
        return Antwort(200, {"series": werte + [[werte[-1][0] + 3_600_000, None]]})  # Zukunft: leer

    monkeypatch.setattr(daten.requests, "get", get)
    monkeypatch.setattr(daten.time, "sleep", lambda s: None)
    monkeypatch.setattr(daten, "lade_historie", lambda: voll[voll.index < montag])

    df = daten.aktuelle_historie(preise_bis="2026-12-24", prognosen_bis="2026-12-24")
    pd.testing.assert_frame_equal(df, voll, check_freq=False)


def test_smard_fuellt_luecken_von_energy_charts(monkeypatch):
    """Ohne Internet: Energy-Charts antwortet, aber der letzte Tag und eine Solarstunde fehlen."""
    voll = lade_historie().loc[:"2026-12-23 22:00"]
    neu = voll.loc["2026-12-21 23:00":]
    heute = neu.index < "2026-12-22 23:00"
    prognosen = neu.loc[heute, EXOGEN].copy()
    prognosen.iloc[5, 3] = np.nan
    geladen = []

    def smard(start, end, filter_nr, region="DE"):
        geladen.append(set(filter_nr))
        return neu[list(filter_nr)] + 1  # an der 1 ist die Quelle erkennbar

    monkeypatch.setattr(daten, "lade_historie", lambda: voll[voll.index < neu.index[0]])
    monkeypatch.setattr(daten, "lade_preise", lambda a, b: neu.loc[heute, "preis"])
    monkeypatch.setattr(daten, "lade_prognosen", lambda a, b: prognosen)
    monkeypatch.setattr(daten, "lade_nachbarn", lambda a, b, ch: neu[list(NACHBARN)])
    monkeypatch.setattr(daten, "lade_smard", smard)
    df = daten.aktuelle_historie(preise_bis="2026-12-22", prognosen_bis="2026-12-23").loc[neu.index]
    assert geladen == [set(EXOGEN)]  # Preise waren vollstaendig
    erwartet = neu[EXOGEN].add(np.where(heute, 0, 1), axis=0)
    erwartet.iloc[5, 3] = neu["solar"].iloc[5] + 1
    pd.testing.assert_frame_equal(df[EXOGEN], erwartet, check_freq=False)


def test_gfs_springt_nur_ein_wenn_offizielle_prognosen_fehlen(monkeypatch):
    """Ohne Internet: Wetterlaeufe aus dem Archiv, zwei Tage ohne offizielle Wind- und Solarprognosen."""
    monkeypatch.setattr(gfs, "lade_lauf", lambda tag: pytest.fail("kein Download erwartet"))
    monkeypatch.setattr(gfs, "_baeume", lambda: XGBRegressor(n_estimators=60, n_jobs=-1))
    df = lade_historie().loc["2024-12":"2026-12-22 22:00"]
    tag = pd.Timestamp("2026-12-22")
    gleich, quelle = mit_ersatz(df, tag)
    assert gleich is df and quelle == "offiziell"

    leer = df.copy()
    offen = liefertag(df.index) >= tag - pd.Timedelta(days=1)
    leer.loc[offen, daten.WETTER] = np.nan
    voll, quelle = mit_ersatz(leer, tag)
    assert quelle == "GFS" and voll[daten.WETTER].notna().all(axis=None)
    pd.testing.assert_frame_equal(voll[~offen], df[~offen])
    abweichung = (voll.loc[offen, "wind_onshore"] - df.loc[offen, "wind_onshore"]).abs().mean()
    assert abweichung < 0.4 * df["wind_onshore"].mean()
    assert prognose(df["preis"], voll, tag).notna().all()


def test_indikatoren_ohne_blick_in_die_zukunft():
    """Istwerte ab D-1 und deutsche Prognosen ab D+1 duerfen die Zusatzmerkmale von D nicht veraendern."""
    df, ind = lade_historie().loc["2024-06":], lade_indikatoren().loc["2024-06":]
    X = merkmale(df["preis"], df)
    tag = liefertag(X.index)
    for t in ("2025-10-26", "2026-12-23"):
        d = pd.Timestamp(t)
        ind2, df2 = ind.copy(), df.copy()
        ind2.loc[liefertag(ind.index) >= d - pd.Timedelta(days=1), [c for c in ind if c.startswith("ist_")]] = np.nan
        df2.loc[tag > d] = np.nan
        a = zusatzmerkmale(X, df, ind, tag)[tag == d]
        assert a.notna().all(axis=None) and a.shape[1] == X.shape[1] + 14
        pd.testing.assert_frame_equal(a, zusatzmerkmale(X, df2, ind2, tag)[tag == d])


def test_preisniveau_folgt_einem_preissturz():
    """Halbieren sich die Preise, muss das neue Niveau nach wenigen Tagen sichtbar sein."""
    df = lade_2025()
    sturz = pd.Timestamp("2025-11-10")
    df["preis"] = np.where(liefertag(df.index) < sturz, 100.0, 50.0)
    X = merkmale(df["preis"], df)
    vier_tage_spaeter = X[liefertag(X.index) == sturz + pd.Timedelta(days=4)]
    assert (vier_tage_spaeter["aktuell_2d"] < vier_tage_spaeter["aktuell_5d"]).all()
    assert vier_tage_spaeter["aktuell_2d"].mean() < 70 < vier_tage_spaeter["preis_aehnliche_last"].mean()
    assert (vier_tage_spaeter["niveau_1d"] < -20).all()


def test_protokoll_ueberschreibt_keine_prognose(monkeypatch):
    """Ohne Internet: gespeicherte Prognosen bleiben, echte Preise werden nur nachgetragen."""
    voll = lade_historie().loc["2024-12":"2026-12-23 22:00"]
    tag, jetzt = pd.Timestamp("2026-12-23"), pd.Timestamp("2026-12-22 20:00")
    monkeypatch.setattr(protokoll, "aktuelle_historie", lambda **k: voll)
    monkeypatch.setattr(protokoll, "lade_smard", lambda *a: voll[["preis"]])
    log = protokoll.ergaenze_prognose(protokoll.lies().iloc[:0], tag, jetzt)
    assert len(log) == 24 and log["preis"].isna().all() and log[["prognose", "baseline"]].notna().all(axis=None)
    assert np.isclose(log["baseline"].iloc[10], voll["preis"][liefertag(voll.index) == "2026-12-22"].iloc[10])
    assert protokoll.ergaenze_prognose(log, tag, jetzt + pd.Timedelta(hours=1)) is log
    vorher = log["prognose"].copy()
    log = protokoll.ergaenze_preise(log)
    pd.testing.assert_series_equal(log["prognose"], vorher)
    fehler = protokoll.fehler_je_tag(log).loc["2026-12-23"]
    assert np.isclose(fehler["Fehler"], (vorher - voll["preis"].reindex(log.index)).abs().mean())


def test_spitzenmodell_erkennt_risiko():
    """Das Risiko ist eine Wahrscheinlichkeit und in echten Spitzenstunden hoeher als sonst."""
    df = lade_2025()
    X = merkmale(df["preis"], df)
    m = trainieren(XGBoostSpitzen, X, df["preis"], "2025-10-01", jahre=1)
    ziel = X[liefertag(X.index) >= "2025-10-01"]
    p = pd.Series(m.spitzenrisiko(ziel), ziel.index)
    spitze = (df["preis"] - X["mittel_28d"]) / X["streuung_28d"] > 2
    assert m.mit_spitzen_ and p.between(0, 1).all() and np.isfinite(m.predict(ziel)).all()
    assert p[spitze[p.index]].mean() > 5 * p[~spitze[p.index]].mean()
