"""Israeli work calendar: Sunday to Thursday, without Israeli holidays."""
from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache
from typing import Dict, List

import holidays

ISRAELI_WORK_WEEKDAYS = {6, 0, 1, 2, 3}  # Python weekday(): Sunday=6 .. Thursday=3


@lru_cache(maxsize=None)
def _holidays_for_year(year: int) -> Dict[date, str]:
    return dict(holidays.country_holidays("IL", years=year, language="en_US"))  # English names in the UI


def holiday_name(day: date) -> str | None:
    return _holidays_for_year(day.year).get(day)


def is_working_day(day: date) -> bool:
    return day.weekday() in ISRAELI_WORK_WEEKDAYS and holiday_name(day) is None


def working_days(start: date, end: date) -> List[date]:
    """All working days from start to end, both included."""
    days = []
    day = start
    while day <= end:
        if is_working_day(day):
            days.append(day)
        day += timedelta(days=1)
    return days


def holidays_on_workweek(start: date, end: date) -> List[tuple]:
    """Holidays that fall on Sunday-Thursday in the period (these are the days we deduct)."""
    out = []
    day = start
    while day <= end:
        name = holiday_name(day)
        if name and day.weekday() in ISRAELI_WORK_WEEKDAYS:
            out.append((day, name))
        day += timedelta(days=1)
    return out
