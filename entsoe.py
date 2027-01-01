"""Download German day-ahead prices and forecasts from the ENTSO-E Transparency Platform.

ENTSO-E is the association of European transmission system operators (TSOs). EU Regulation 543/2013
obliges TSOs and power exchanges to publish this data there, so it is the official source.

    python entsoe.py      # short check: is the token valid and does the data arrive?

The API needs a personal token. It is read from the environment variable ENTSOE_API_TOKEN or from
the file .env in this folder (see .env.example). Git ignores .env, so the token never gets online.

API guide: https://transparencyplatform.zendesk.com/hc/en-us/articles/15692855254548
"""
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

API = "https://web-api.tp.entsoe.eu/api"
TOKEN_NAME = "ENTSOE_API_TOKEN"
ENV_FILE = Path(__file__).with_name(".env")

GERMANY = "10Y1001A1001A83F"  # country without Luxembourg, like the load in historie.csv.gz
# Germany, Austria and Luxembourg were one bidding zone until 30 September 2018.
ZONES = [("10Y1001A1001A63L", None, "2018-10-01"),   # DE-AT-LU
         ("10Y1001A1001A82H", "2018-10-01", None)]   # DE-LU
QUARTER_HOURLY_SINCE = pd.Timestamp("2025-10-01")    # first delivery day with 15-minute prices
WIND_SOLAR = {"B19": "wind_onshore", "B18": "wind_offshore", "B16": "solar"}
FORECASTS = ["load", *WIND_SOLAR.values()]
RESOLUTIONS = {"PT15M": "15min", "PT30M": "30min", "PT60M": "60min"}


class EntsoeError(Exception):
    """ENTSO-E cannot be used right now. The message never contains the token."""


def read_token():
    """Token from the environment or from .env, None if there is none."""
    token = os.environ.get(TOKEN_NAME, "").strip()
    if not token and ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == TOKEN_NAME:
                token = value.strip().strip("\"'")
    return token or None


def _utc(day):
    """Start of a German calendar day in UTC (22:00 or 23:00 on the day before)."""
    return pd.Timestamp(day).normalize().tz_localize("Europe/Berlin").tz_convert("UTC").tz_localize(None)


def hours(start, end):
    """All hours (UTC) of the delivery days `start` to `end` (included): 23, 24 or 25 per day."""
    return pd.date_range(_utc(start), _utc(pd.Timestamp(end) + pd.Timedelta(days=1)), freq="1h", inclusive="left")


def _name(element):
    """Tag without the XML namespace, which changes with the document version."""
    return element.tag.rsplit("}", 1)[-1]


def _text(element, name):
    """Text of the first element called `name`, None if there is none."""
    return next((e.text.strip() for e in element.iter() if _name(e) == name and e.text), None)


def _request(token, attempts=4, **params):
    """Send one query and return the XML document, or None if there is no data for it."""
    for attempt in range(attempts):
        if attempt:
            time.sleep(5 * 2 ** (attempt - 1))
        # The token is part of the URL, and requests prints the URL in its error messages.
        # So only the type of an error is passed on, never its text.
        try:
            r = requests.get(API, params={"securityToken": token, **params}, timeout=120)
        except requests.RequestException as e:
            problem = type(e).__name__
            continue
        if r.status_code == 401:
            raise EntsoeError(f"ENTSO-E does not accept the token. Please check {TOKEN_NAME}.")
        if r.status_code == 429 or r.status_code >= 500:
            problem = f"HTTP {r.status_code}"
            continue
        try:
            root = ET.fromstring(r.content)
        except ET.ParseError:
            problem = f"HTTP {r.status_code}, no valid XML"
            continue
        if _name(root) != "Acknowledgement_MarketDocument":
            return root
        # An acknowledgement instead of data: nothing published yet, or the query is wrong
        reason = next((_text(e, "text") for e in root.iter() if _name(e) == "Reason"), None) or "no reason given"
        if "no matching data" in reason.lower():
            return None
        raise EntsoeError(f"ENTSO-E rejected the query: {reason.replace(token, '***')}")
    raise EntsoeError(f"ENTSO-E does not answer ({problem}).")


def parse(root, value):
    """Yield (time series element, resolution, values in UTC) for each period in the document."""
    for series in (e for e in root.iter() if _name(e) == "TimeSeries"):
        repeats = _text(series, "curveType") == "A03"
        for period in (e for e in series if _name(e) == "Period"):
            start, end = (pd.Timestamp(_text(period, n)).tz_localize(None) for n in ("start", "end"))
            resolution = RESOLUTIONS[_text(period, "resolution")]
            points = {int(_text(p, "position")) - 1: float(_text(p, value)) for p in period if _name(p) == "Point"}
            index = pd.date_range(start, end, freq=resolution, inclusive="left")
            s = pd.Series(points, dtype=float).reindex(range(len(index)))
            # Curve type A03 leaves out a point if its value is the same as the one before
            yield series, resolution, pd.Series((s.ffill() if repeats else s).values, index)


def _hourly(parts, start, end):
    """Join the periods, keep `start` to `end` (UTC, without `end`) and average to full hours."""
    if not parts:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    s = pd.concat(parts)
    s = s[~s.index.duplicated()].sort_index()
    return s[(s.index >= start) & (s.index < end)].resample("1h").mean()


def _query(token, start, end, **params):
    """Query `start` to `end` (UTC). The API allows at most one year per request."""
    while start < end:
        stop = min(start + pd.Timedelta(days=365), end)
        root = _request(token, **params, periodStart=f"{start:%Y%m%d%H%M}", periodEnd=f"{stop:%Y%m%d%H%M}")
        if root is not None:
            yield root
        start = stop


def _is_main_auction(series, resolution, day):
    """True for the European day-ahead auction at 12:00, whose prices this project forecasts.

    ENTSO-E also lists a second German auction. New documents number the auctions (1 = main auction),
    old ones do not. There, the resolution tells them apart: the main auction was hourly until
    30 September 2025.
    """
    number = _text(series, "classificationSequence_AttributeInstanceComponent.position")
    if number is not None:
        return number == "1"
    return resolution == ("60min" if day < QUARTER_HOURLY_SINCE else "15min")


def load_prices(token, start, end):
    """Hourly day-ahead prices in €/MWh for the delivery days `start` to `end` (included)."""
    a, b = _utc(start), _utc(pd.Timestamp(end) + pd.Timedelta(days=1))
    parts = []
    for zone, first, stop in ZONES:
        zone_a, zone_b = max(a, _utc(first)) if first else a, min(b, _utc(stop)) if stop else b
        for root in _query(token, zone_a, zone_b, documentType="A44", in_Domain=zone, out_Domain=zone,
                           **{"contract_MarketAgreement.type": "A01"}):
            for series, resolution, s in parse(root, "price.amount"):
                # A period starts at German midnight, so 2 hours later it is the delivery day in UTC too
                if _is_main_auction(series, resolution, s.index[0] + pd.Timedelta(hours=2)):
                    parts.append(s[(s.index >= zone_a) & (s.index < zone_b)])
    return _hourly(parts, a, b).rename("preis")


def load_forecasts(token, start, end):
    """Hourly day-ahead forecasts of load, wind and solar in MW, `start` to `end` (included).

    The load forecast is published at least two hours before the auction closes (so by 10:00),
    wind and solar only by 18:00, which is after the auction (Regulation 543/2013, articles 6 and 14).
    """
    a, b = _utc(start), _utc(pd.Timestamp(end) + pd.Timedelta(days=1))
    parts = {name: [] for name in FORECASTS}
    for root in _query(token, a, b, documentType="A65", processType="A01", outBiddingZone_Domain=GERMANY):
        parts["load"] += [s for _, _, s in parse(root, "quantity")]
    for root in _query(token, a, b, documentType="A69", processType="A01", in_Domain=GERMANY):
        for series, _, s in parse(root, "quantity"):
            if _text(series, "psrType") in WIND_SOLAR:
                parts[WIND_SOLAR[_text(series, "psrType")]].append(s)
    return pd.concat({name: _hourly(p, a, b) for name, p in parts.items()}, axis=1)


if __name__ == "__main__":
    token = read_token()
    if not token:
        raise SystemExit(f"No token found. Copy .env.example to .env and enter your token after {TOKEN_NAME}=")
    yesterday = pd.Timestamp.now("Europe/Berlin").tz_localize(None).normalize() - pd.Timedelta(days=1)
    try:
        df = pd.concat([load_prices(token, yesterday, yesterday), load_forecasts(token, yesterday, yesterday)], axis=1)
    except EntsoeError as e:
        raise SystemExit(str(e))
    print(df.round(1).to_string())
    missing = df.columns[df.isna().any() | (len(df) < 23)].tolist()
    print(f"\nToken works. Data for {yesterday:%d %B %Y}: "
          + (f"values missing in {', '.join(missing)}." if missing else "complete."))
