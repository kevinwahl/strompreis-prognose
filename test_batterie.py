"""python -m pytest test_batterie.py"""
import numpy as np
import pytest

from batterie import KAPAZITAET, LEISTUNG, WIRKUNGSGRAD, fahrplan

ETA = np.sqrt(WIRKUNGSGRAD)


def test_physik_eingehalten():
    rng = np.random.default_rng(0)
    for n in (23, 24, 25):
        x = fahrplan(rng.normal(50, 80, n))  # auch negative Preise
        stand = np.cumsum(-x.clip(max=0) * ETA - x.clip(min=0) / ETA)
        assert abs(x).max() <= LEISTUNG + 1e-6
        assert stand.min() >= -1e-6 and stand.max() <= KAPAZITAET + 1e-6
        assert abs(stand[-1]) < 1e-6


def test_erloes_von_hand():
    """Kaufen zu 0, verkaufen zu 100: Voll laden (2 MWh), 2 * eta MWh kommen im Netz an."""
    preise = np.r_[np.zeros(12), np.full(12, 100.0)]
    assert fahrplan(preise) @ preise == pytest.approx(100 * KAPAZITAET * ETA)


def test_kein_handel_ohne_lohnende_spanne():
    assert np.allclose(fahrplan(np.r_[np.full(12, 95.0), np.full(12, 100.0)]), 0)
