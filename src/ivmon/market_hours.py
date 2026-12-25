"""Schedule gate: should a scheduled run collect a snapshot right now?

GitHub often starts scheduled jobs hours late, and outside US market hours the
vendor returns empty 0/0 quotes. So the workflow is scheduled several times a
day, and this gate lets a run through only if the market is open and today has
no complete market-hours snapshot yet.

`python -m ivmon.market_hours` prints run=true or run=false, the format GitHub
Actions expects for a step output. The reason goes to stderr.
"""
import sys
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import duckdb
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday,
    sunday_to_monday,
)

from ivmon import config
from ivmon.db import get_connection, init_schema

NEW_YORK = ZoneInfo("America/New_York")


class NYSECalendar(AbstractHolidayCalendar):
    """Regular NYSE full-day closures. One-off closures are not covered."""

    rules = [
        # A Saturday New Year's Day is not moved to Friday by the NYSE.
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
    ]


def is_trading_day(day: date) -> bool:
    return day.weekday() < 5 and NYSECalendar().holidays(day, day).empty


def session_close(day: date) -> time:
    """4pm New York, or 1pm on the regular early-close days."""
    thanksgiving_friday = day.month == 11 and day.weekday() == 4 and 23 <= day.day <= 29
    if thanksgiving_friday or (day.month, day.day) in ((7, 3), (12, 24)):
        return time(13, 0)
    return time(16, 0)


def is_market_open(now_utc: datetime) -> bool:
    """True inside the regular session, once delayed quotes cover the open."""
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    now = now_utc.astimezone(NEW_YORK)
    opens = (datetime.combine(now.date(), time(9, 30))
             + timedelta(minutes=config.MARKET_OPEN_BUFFER_MINUTES)).time()
    return is_trading_day(now.date()) and opens <= now.time() < session_close(now.date())


def has_snapshot_today(con: duckdb.DuckDBPyConnection, now_utc: datetime) -> bool:
    """True if one market-hours snapshot from today holds enough rows for every ticker."""
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    today = now_utc.astimezone(NEW_YORK).date()
    rows = con.execute(
        "SELECT snapshot_ts, underlying FROM raw_quotes WHERE snapshot_ts >= ? "
        "GROUP BY 1, 2 HAVING count(*) FILTER (WHERE bid > 0) >= ?",
        [now_utc.astimezone(timezone.utc).replace(tzinfo=None) - timedelta(days=1),
         config.ALERT_MIN_ROWS_PER_TICKER]).fetchall()
    found: dict[datetime, set[str]] = {}
    for ts, ticker in rows:
        if ts.replace(tzinfo=timezone.utc).astimezone(NEW_YORK).date() == today and is_market_open(ts):
            found.setdefault(ts, set()).add(ticker)
    return any(set(config.TICKERS) <= tickers for tickers in found.values())


def should_run(con: duckdb.DuckDBPyConnection, now_utc: datetime) -> tuple[bool, str]:
    if not is_market_open(now_utc):
        return False, "US options market is closed"
    if has_snapshot_today(con, now_utc):
        return False, "today's market-hours snapshot already exists"
    return True, "market is open and today has no snapshot yet"


def main() -> int:
    con = get_connection()
    init_schema(con)
    run, reason = should_run(con, datetime.now(timezone.utc))
    print(f"run={'true' if run else 'false'}")
    print(reason, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
