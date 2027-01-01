"""python -m pytest test_entsoe.py

Runs without internet and without a token: a small stand-in answers like the ENTSO-E API.
"""
import numpy as np
import pandas as pd
import pytest
import requests

import compare_sources
import daten
import entsoe
from daten import lade_historie

TOKEN = "secret-token-123"
MAIN, SECOND = 1, 2
NO_DATA = "<Acknowledgement_MarketDocument xmlns='x'><Reason><code>999</code><text>{}</text></Reason></Acknowledgement_MarketDocument>"


def series_xml(s, value, resolution, curve="A01", psr=None, auction=None):
    """One TimeSeries as ENTSO-E sends it. A03 leaves out values that repeat the one before."""
    step = {"PT60M": "1h", "PT15M": "15min"}[resolution]
    points = "".join(f"<Point><position>{i + 1}</position><{value}>{v}</{value}></Point>" for i, v in enumerate(s)
                     if curve == "A01" or i == 0 or v != s.iloc[i - 1])
    return ("<TimeSeries>"
            + (f"<classificationSequence_AttributeInstanceComponent.position>{auction}"
               "</classificationSequence_AttributeInstanceComponent.position>" if auction else "")
            + f"<curveType>{curve}</curveType>"
            + (f"<MktPSRType><psrType>{psr}</psrType></MktPSRType>" if psr else "")
            + f"<Period><timeInterval><start>{s.index[0]:%Y-%m-%dT%H:%MZ}</start>"
              f"<end>{s.index[-1] + pd.Timedelta(step):%Y-%m-%dT%H:%MZ}</end></timeInterval>"
              f"<resolution>{resolution}</resolution>{points}</Period></TimeSeries>")


class Answer:
    def __init__(self, text, status=200):
        self.content, self.status_code = text.encode(), status


class FakeApi:
    """Answers queries with the values in `df`, one TimeSeries per delivery day."""

    def __init__(self, df):
        self.df, self.queries = df, []

    def get(self, url, params=None, timeout=None):
        assert url == entsoe.API and params["securityToken"] == TOKEN
        self.queries.append(params)
        a, b = (pd.to_datetime(params[k], format="%Y%m%d%H%M") for k in ("periodStart", "periodEnd"))
        assert b - a <= pd.Timedelta(days=366), "the API refuses more than one year"
        df = self.df[(self.df.index >= a) & (self.df.index < b)]
        days = df.index.tz_localize("UTC").tz_convert("Europe/Berlin").date
        parts = []
        for _, d in df.groupby(days):
            if params["documentType"] == "A44":
                quarter = d["preis"].resample("15min").ffill().reindex(
                    pd.date_range(d.index[0], periods=4 * len(d), freq="15min"), method="ffill")
                parts.append(series_xml(quarter + 7, "price.amount", "PT15M", "A03", auction=SECOND))
                parts.append(series_xml(d["preis"], "price.amount", "PT60M", "A03", auction=MAIN))
            elif params["documentType"] == "A65":
                parts.append(series_xml(d["load"], "quantity", "PT60M"))
            else:
                parts += [series_xml(d[name], "quantity", "PT60M", psr=psr)
                          for psr, name in entsoe.WIND_SOLAR.items() if d[name].notna().all()]
        return Answer(f"<Document xmlns='urn:x'>{''.join(parts)}</Document>" if parts
                      else NO_DATA.format("No matching data found"))


@pytest.fixture
def no_waiting(monkeypatch):
    monkeypatch.setattr(entsoe.time, "sleep", lambda s: None)


def answer_with(monkeypatch, get):
    monkeypatch.setattr(entsoe.requests, "get", get)


def test_token_from_file_and_environment(monkeypatch):
    assert entsoe.read_token() is None
    entsoe.ENV_FILE.write_text(f"# comment\n{entsoe.TOKEN_NAME}=\n", encoding="utf-8")
    assert entsoe.read_token() is None  # the copied example file without a token
    entsoe.ENV_FILE.write_text(f'# comment\n{entsoe.TOKEN_NAME} = "{TOKEN}"\n', encoding="utf-8-sig")
    assert entsoe.read_token() == TOKEN
    monkeypatch.setenv(entsoe.TOKEN_NAME, "other")
    assert entsoe.read_token() == "other"


@pytest.mark.parametrize("failure, message", [
    (requests.ConnectionError(f"https://x/api?securityToken={TOKEN}"), "ConnectionError"),
    (Answer("", 503), "HTTP 503"), (Answer("", 401), "does not accept the token"),
    (Answer("<html>", 200), "no valid XML"), (Answer(NO_DATA.format(f"bad query {TOKEN}"), 400), "rejected")])
def test_errors_never_show_the_token(monkeypatch, no_waiting, failure, message):
    def get(*args, **kwargs):
        if isinstance(failure, Exception):
            raise failure
        return failure

    answer_with(monkeypatch, get)
    with pytest.raises(entsoe.EntsoeError, match=message) as e:
        entsoe.load_prices(TOKEN, "2025-07-15", "2025-07-15")
    assert TOKEN not in str(e.getrepr(chain=True, style="short"))


def test_omitted_points_repeat_the_last_value_only_for_a03():
    s = pd.Series([5.0, 5.0, 5.0, 8.0], pd.date_range("2025-07-14 22:00", periods=4, freq="1h"))
    xml = series_xml(s, "quantity", "PT60M", "A03")
    assert xml.count("<Point>") == 2
    parsed = [v.tolist() for _, _, v in entsoe.parse(entsoe.ET.fromstring(f"<D>{xml}</D>"), "quantity")]
    assert parsed == [[5, 5, 5, 8]]
    gap = xml.replace("A03", "A01")  # here a missing point is really missing
    (_, _, v), = entsoe.parse(entsoe.ET.fromstring(f"<D>{gap}</D>"), "quantity")
    assert v.isna().tolist() == [False, True, True, False]


@pytest.mark.parametrize("day, main", [("2024-01-15", "PT60M"), ("2025-11-15", "PT15M")])
def test_only_the_main_auction_counts_in_old_documents(monkeypatch, day, main):
    """Old documents do not number the auctions. Then the resolution decides."""
    start = pd.Timestamp(day) - pd.Timedelta(hours=1)
    hourly = pd.Series(50.0, pd.date_range(start, periods=24, freq="1h"))
    quarter = pd.Series(np.tile([10.0, 20.0, 30.0, 40.0], 24), pd.date_range(start, periods=96, freq="15min"))
    xml = series_xml(quarter, "price.amount", "PT15M") + series_xml(hourly, "price.amount", "PT60M")
    answer_with(monkeypatch, lambda *a, **k: Answer(f"<D>{xml}</D>"))
    p = entsoe.load_prices(TOKEN, day, day)
    assert len(p) == 24 and (p == (50 if main == "PT60M" else 25)).all()  # 25 = mean of the 4 quarter hours


def test_download_equals_history(monkeypatch):
    """Clock changes, several years and the change of bidding zone on 1 October 2018."""
    history = lade_historie().loc["2018-08-31 22:00":"2020-04-30 21:00"]
    api = FakeApi(history)
    answer_with(monkeypatch, api.get)
    p = entsoe.load_prices(TOKEN, "2018-09-01", "2020-04-30")
    f = entsoe.load_forecasts(TOKEN, "2018-09-01", "2020-04-30")
    pd.testing.assert_series_equal(p, history["preis"], check_freq=False, check_names=False)
    pd.testing.assert_frame_equal(f, history[entsoe.FORECASTS], check_freq=False, check_names=False)
    zones = {(q["in_Domain"], q["periodStart"], q["periodEnd"]) for q in api.queries if q["documentType"] == "A44"}
    assert ("10Y1001A1001A63L", "201808312200", "201809302200") in zones
    assert min(start for zone, start, _ in zones if zone == "10Y1001A1001A82H") == "201809302200"
    for day, n in (("2019-03-31", 23), ("2019-10-27", 25)):
        assert len(entsoe.load_prices(TOKEN, day, day)) == len(entsoe.hours(day, day)) == n


@pytest.fixture
def stored_until_20_december(monkeypatch):
    """History ends on 20 December 2026. Energy-Charts only answers if a test allows it."""
    full = lade_historie().loc[:"2026-12-22 22:00"]
    short = full[full.index < "2026-12-20 23:00"]
    monkeypatch.setattr(daten, "lade_historie", lambda: short)
    monkeypatch.setattr(daten, "lade_nachbarn", lambda *a: full.loc[short.index[-1] + pd.Timedelta(hours=1):, list(daten.NACHBARN)])
    calls = []

    def energy_charts(*args):
        calls.append(args)
        return [full.loc[short.index[-1] + pd.Timedelta(hours=1):, compare_sources.COLUMNS]]

    monkeypatch.setattr(daten, "_lade_deutschland", energy_charts)
    monkeypatch.setenv(entsoe.TOKEN_NAME, TOKEN)
    return full, calls


def extended():
    return daten.aktuelle_historie(preise_bis="2026-12-22", prognosen_bis="2026-12-22")


def test_entsoe_is_the_main_source(monkeypatch, stored_until_20_december):
    full, calls = stored_until_20_december
    answer_with(monkeypatch, FakeApi(full).get)
    pd.testing.assert_frame_equal(extended(), full, check_freq=False)
    assert not calls


def test_fallback_without_token(monkeypatch, stored_until_20_december, capsys):
    full, calls = stored_until_20_december
    monkeypatch.delenv(entsoe.TOKEN_NAME)
    answer_with(monkeypatch, None)  # any query would fail
    pd.testing.assert_frame_equal(extended(), full, check_freq=False)
    assert calls and "No ENTSO-E token" in capsys.readouterr().out


def test_fallback_if_entsoe_is_down(monkeypatch, no_waiting, stored_until_20_december, capsys):
    full, calls = stored_until_20_december
    answer_with(monkeypatch, lambda *a, **k: Answer("", 503))
    pd.testing.assert_frame_equal(extended(), full, check_freq=False)
    assert calls and "HTTP 503" in capsys.readouterr().out


def test_gaps_are_filled(monkeypatch, stored_until_20_december, capsys):
    full, calls = stored_until_20_december
    incomplete = full.copy()
    incomplete.loc["2026-12-21 23:00":, "solar"] = np.nan
    answer_with(monkeypatch, FakeApi(incomplete).get)
    pd.testing.assert_frame_equal(extended(), full, check_freq=False)
    assert calls and "missing values (solar)" in capsys.readouterr().out


def test_comparison_finds_differences():
    history = lade_historie().loc["2025-10"]
    new = history[compare_sources.COLUMNS].copy()
    new.iloc[:10, new.columns.get_loc("load")] += 100
    new.iloc[0, new.columns.get_loc("solar")] = np.nan
    t = compare_sources.compare_values(history, new)
    assert t.loc["preis", "identical"] == 1 and t.loc["solar", "missing"] == 1
    assert np.isclose(t.loc["load", "max diff"], 100) and np.isclose(t.loc["load", "identical"], 1 - 10 / len(history))
