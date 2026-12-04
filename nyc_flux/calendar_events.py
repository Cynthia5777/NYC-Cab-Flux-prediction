"""Hand-curated holiday and special-event calendar for New York City, 2023-2024.

Replaces the generic ``holidays`` package flags, which include days that do not
move taxi demand (e.g. Lincoln's Birthday, Susan B. Anthony Day) and miss the
NYC-specific days that do. All dates are local New York time. A day-level flag
covers all 24 hours of that day unless explicit hours are given.

Holidays (feature group ``holidays``, part of the main model - the brief's "holidays")
-------------------------------------------------------------------------------------
* ``holiday_federal``            - federal holidays with broad closures (offices, schools).
* ``holiday_partial_closure``    - weekdays with government and/or public-school
  closures while most businesses stay open: Columbus / Indigenous Peoples' Day,
  Veterans Day (as observed), Election Day, plus the religious / cultural
  holidays on which NYC public schools close (Lunar New Year, Good Friday,
  Eid al-Fitr, Eid al-Adha, Rosh Hashanah, Yom Kippur, Diwali) when they fall on
  a weekday. Weekend occurrences are dropped: schools are closed anyway and the
  data show no effect (daily volume within ~5% of normal), so they would only
  dilute the flag. On weekdays both kinds cut the 7-9 am peak by 5-30%.
* ``holiday_eve_period``         - days around major holidays when commuting collapses
  but leisure travel peaks: Thanksgiving eve, Black Friday, Christmas Eve,
  Dec 26-30 and New Year's Eve.

Special events (feature group ``special_events``, NOT in the default feature set)
-------------------------------------------------------------------------------
Not in the brief's feature list and partly chosen after looking at the data, so
they are kept for an explicit with/without experiment only.

* ``event_un_general_assembly`` - UN General Assembly high-level week (NYC DOT
  gridlock alert week, heavy street closures in Midtown East).
* ``event_gridlock_alert_day``  - other NYC DOT "Gridlock Alert Days" (holiday season).
* ``event_large_public``        - large one-off public events: NYC Marathon, US Open,
  Pride March, St Patrick's Day Parade, Global Citizen Festival, Macy's
  Thanksgiving parade, July 4 fireworks, New Year's Eve in Times Square.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HOLIDAY_FEDERAL = [
    # 2023: New Year (observed), MLK, Presidents, Memorial, Juneteenth, Independence,
    # Labor, Thanksgiving, Christmas
    "2023-01-02", "2023-01-16", "2023-02-20", "2023-05-29", "2023-06-19",
    "2023-07-04", "2023-09-04", "2023-11-23", "2023-12-25",
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-05-27", "2024-06-19",
    "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25",
]

HOLIDAY_PARTIAL_CLOSURE = [
    # Columbus / Indigenous Peoples' Day, Veterans Day (observed), Election Day
    "2023-10-09", "2023-11-10", "2023-11-07",
    "2024-10-14", "2024-11-11", "2024-11-05",
]

HOLIDAY_EVE_PERIOD = [
    "2023-11-22", "2023-11-24",  # Thanksgiving eve, Black Friday
    "2024-11-27", "2024-11-29",
    *[f"{y}-12-{d:02d}" for y in (2023, 2024) for d in (24, 26, 27, 28, 29, 30, 31)],
]

EVENT_UN_GENERAL_ASSEMBLY = [
    *pd.date_range("2023-09-18", "2023-09-22").strftime("%Y-%m-%d"),
    *pd.date_range("2024-09-23", "2024-09-27").strftime("%Y-%m-%d"),
]

EVENT_GRIDLOCK_ALERT_DAY = [
    "2023-11-15", "2023-11-16", "2023-11-21", "2023-11-29", "2023-11-30",
    "2023-12-01", "2023-12-05", "2023-12-06", "2023-12-07", "2023-12-08",
    "2023-12-12", "2023-12-13", "2023-12-14", "2023-12-15",
    "2024-11-20", "2024-11-21", "2024-11-22", "2024-11-26",
    "2024-12-03", "2024-12-04", "2024-12-05", "2024-12-06", "2024-12-10",
    "2024-12-11", "2024-12-12", "2024-12-13", "2024-12-17", "2024-12-18", "2024-12-19",
]

# NYC public-school closure days for religious / cultural holidays (official school
# calendar). Only the weekday ones enter holiday_partial_closure.
RELIGIOUS_CULTURAL_DAYS = [
    "2023-01-22", "2024-02-10",              # Lunar New Year
    "2023-04-07", "2024-03-29",              # Good Friday
    "2023-04-21", "2024-04-10",              # Eid al-Fitr
    "2023-06-28", "2024-06-17",              # Eid al-Adha
    "2023-09-16", "2023-09-17",              # Rosh Hashanah
    "2024-10-03", "2024-10-04",
    "2023-09-25", "2024-10-12",              # Yom Kippur
    "2023-11-12", "2024-11-01",              # Diwali
]

EVENT_LARGE_PUBLIC_DAYS = [
    "2023-11-05", "2024-11-03",              # NYC Marathon
    *pd.date_range("2023-08-28", "2023-09-10").strftime("%Y-%m-%d"),  # US Open
    *pd.date_range("2024-08-26", "2024-09-08").strftime("%Y-%m-%d"),
    "2023-06-25", "2024-06-30",              # Pride March
    "2023-03-17", "2024-03-16",              # St Patrick's Day Parade
    "2023-09-23", "2024-09-28",              # Global Citizen Festival
]
# (start, end) hour timestamps, end inclusive.
EVENT_LARGE_PUBLIC_HOURS = [
    ("2023-11-23 06:00", "2023-11-23 12:00"),  # Macy's Thanksgiving Day Parade (morning)
    ("2024-11-28 06:00", "2024-11-28 12:00"),
    ("2023-07-04 18:00", "2023-07-04 23:00"),  # July 4 fireworks
    ("2024-07-04 18:00", "2024-07-04 23:00"),
    ("2023-01-01 00:00", "2023-01-01 02:00"),  # New Year's Eve, Times Square (tail of 2022)
    ("2023-12-31 18:00", "2024-01-01 02:00"),
    ("2024-12-31 18:00", "2024-12-31 23:00"),
]

HOLIDAY_COLUMNS = ["holiday_federal", "holiday_partial_closure", "holiday_eve_period"]
SPECIAL_EVENT_COLUMNS = ["event_un_general_assembly", "event_gridlock_alert_day", "event_large_public"]
EVENT_COLUMNS = HOLIDAY_COLUMNS + SPECIAL_EVENT_COLUMNS   # every flag built by event_flags()


def _weekdays(days) -> list[str]:
    """Keep only the dates that fall on Monday-Friday."""
    return [d for d in days if pd.Timestamp(d).dayofweek < 5]


def _day_flag(hours: pd.DatetimeIndex, days) -> np.ndarray:
    return np.isin(hours.normalize(), pd.to_datetime(list(days)))


def _hour_flag(hours: pd.DatetimeIndex, ranges) -> np.ndarray:
    m = np.zeros(len(hours), dtype=bool)
    for start, end in ranges:
        m |= (hours >= pd.Timestamp(start)) & (hours <= pd.Timestamp(end))
    return m


def event_flags(hours: pd.DatetimeIndex) -> pd.DataFrame:
    """0/1 flags (int8) for every hour in ``hours``, columns :data:`EVENT_COLUMNS`."""
    hours = pd.DatetimeIndex(hours)
    out = {
        "holiday_federal": _day_flag(hours, HOLIDAY_FEDERAL),
        "holiday_partial_closure": _day_flag(hours, HOLIDAY_PARTIAL_CLOSURE + _weekdays(RELIGIOUS_CULTURAL_DAYS)),
        "holiday_eve_period": _day_flag(hours, HOLIDAY_EVE_PERIOD),
        "event_un_general_assembly": _day_flag(hours, EVENT_UN_GENERAL_ASSEMBLY),
        "event_gridlock_alert_day": _day_flag(hours, EVENT_GRIDLOCK_ALERT_DAY),
        "event_large_public": (_day_flag(hours, EVENT_LARGE_PUBLIC_DAYS)
                               | _hour_flag(hours, EVENT_LARGE_PUBLIC_HOURS)),
    }
    return pd.DataFrame({k: v.astype("int8") for k, v in out.items()}, index=hours)
