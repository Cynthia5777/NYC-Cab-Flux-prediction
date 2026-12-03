"""Hourly calendar table 2023-01-01 .. 2024-12-31 with US/NY public holidays.

Columns: ts, date, hour, dow (0=Mon), month, is_weekend, is_holiday, holiday_name,
         is_holiday_eve (day before a holiday), days_to_holiday (-3..3 window flag)
Usage: python scripts/build_calendar.py --out data/processed
"""
import argparse, os
import holidays
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2024-12-31 23:00")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    hol = holidays.country_holidays("US", subdiv="NY", years=[2022, 2023, 2024, 2025])
    ts = pd.date_range(a.start, a.end, freq="h")
    d = pd.DataFrame({"ts": ts})
    d["date"] = d.ts.dt.date
    d["hour"], d["dow"], d["month"] = d.ts.dt.hour, d.ts.dt.dayofweek, d.ts.dt.month
    d["is_weekend"] = (d.dow >= 5).astype(int)
    d["holiday_name"] = d.date.map(lambda x: hol.get(x, ""))
    d["is_holiday"] = (d.holiday_name != "").astype(int)
    d["is_holiday_eve"] = d.date.map(lambda x: int((x + pd.Timedelta(days=1)) in hol))
    d["near_holiday"] = d.date.map(lambda x: int(any((x + pd.Timedelta(days=k)) in hol for k in range(-3, 4))))
    d.drop(columns="date").to_csv(os.path.join(a.out, "calendar_hourly.csv"), index=False)
    print(sorted({(k, v) for k, v in hol.items() if k.year in (2023, 2024)}))


if __name__ == "__main__":
    main()
