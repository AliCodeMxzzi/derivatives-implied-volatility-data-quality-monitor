from datetime import date, datetime, time

import pytest

from ivmon import config, market_hours as mh
from ivmon.db import get_connection, init_schema


@pytest.mark.parametrize("day, expected", [
    (date(2026, 12, 23), True),
    (date(2026, 12, 25), False),   # Christmas
    (date(2026, 12, 26), False),   # Saturday
    (date(2026, 4, 3), False),     # Good Friday
    (date(2026, 6, 19), False),    # Juneteenth
    (date(2026, 7, 3), False),     # July 4 on a Saturday, observed Friday
    (date(2026, 11, 26), False),   # Thanksgiving
    (date(2027, 1, 1), False),
    (date(2021, 12, 31), True),    # New Year's Day 2022 fell on a Saturday
    (date(2023, 1, 2), False),     # New Year's Day 2023 fell on a Sunday
])
def test_trading_days(day, expected) -> None:
    assert mh.is_trading_day(day) is expected


def test_early_closes() -> None:
    assert mh.session_close(date(2026, 11, 27)) == time(13, 0)
    assert mh.session_close(date(2026, 12, 24)) == time(13, 0)
    assert mh.session_close(date(2026, 12, 23)) == time(16, 0)


@pytest.mark.parametrize("now, expected", [
    (datetime(2026, 12, 23, 14, 44), False),  # winter: 9:44 New York
    (datetime(2026, 12, 23, 14, 45), True),
    (datetime(2026, 12, 23, 20, 59), True),
    (datetime(2026, 12, 23, 21, 0), False),
    (datetime(2026, 7, 1, 13, 45), True),     # summer: one hour earlier in UTC
    (datetime(2026, 7, 1, 20, 0), False),
    (datetime(2026, 12, 24, 18, 0), False),   # early close
])
def test_market_open_uses_new_york_time(now, expected) -> None:
    assert mh.is_market_open(now) is expected


def add_snapshot(con, ts: str, tickers, bid: float = 1.0) -> None:
    for t in tickers:
        con.execute(
            "INSERT INTO raw_quotes (snapshot_ts, underlying, expiry, option_type, strike, bid, ask) "
            f"SELECT TIMESTAMP '{ts}', '{t}', DATE '2027-01-15', 'C', i, {bid}, {bid} "
            f"FROM range(1, {config.ALERT_MIN_ROWS_PER_TICKER + 1}) r(i)").fetchall()


NOW = datetime(2026, 12, 23, 18, 0)


@pytest.mark.parametrize("ts, tickers, bid, expected", [
    ("2026-12-23 16:00:00", config.TICKERS, 1.0, False),      # done today
    ("2026-12-23 16:00:00", config.TICKERS[:-1], 1.0, True),  # a ticker is missing
    ("2026-12-23 16:00:00", config.TICKERS, 0.0, True),       # empty 0/0 quotes
    ("2026-12-23 10:00:00", config.TICKERS, 1.0, True),       # pre-market only
    ("2026-12-22 20:00:00", config.TICKERS, 1.0, True),       # yesterday
])
def test_runs_only_until_today_has_a_complete_snapshot(ts, tickers, bid, expected) -> None:
    con = get_connection(":memory:")
    init_schema(con)
    add_snapshot(con, ts, tickers, bid)
    assert mh.should_run(con, NOW)[0] is expected


def test_closed_market_never_runs() -> None:
    con = get_connection(":memory:")
    init_schema(con)
    assert mh.should_run(con, datetime(2026, 12, 25, 18, 0)) == (False, "US options market is closed")


def test_main_prints_a_step_output(monkeypatch, capsys) -> None:
    con = get_connection(":memory:")
    monkeypatch.setattr(mh, "get_connection", lambda: con)
    assert mh.main() == 0
    assert capsys.readouterr().out in ("run=true\n", "run=false\n")
