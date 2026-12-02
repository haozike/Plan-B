"""Read-only audit of the downloaded Jiangjia Ravine event and rainfall sheets."""

from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
import re

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[2] / "外部数据" / "问题3" / "蒋家沟"
EVENT_DIR = ROOT / "Kinematic data of debris flow at Jiangjia Ravine"
RAIN_DIR = ROOT / (
    "Rainfall_data_measured_at_minute_interval_at_Jiangjia_Ravine_and_Xiaojiang_River_Catchment"
)


def parse_start(value: object, year: int) -> datetime | None:
    parts = [int(v) for v in re.findall(r"\d+", str(value))]
    if parts and parts[0] == year:
        parts = parts[1:]
    if len(parts) < 4:
        return None
    try:
        return datetime(year, parts[0], parts[1], parts[2], parts[3])
    except ValueError:
        return None


events = []
for path in sorted(EVENT_DIR.rglob("*.xlsx")):
    if not re.fullmatch(r"\d{6}\.xlsx", path.name):
        continue
    workbook = load_workbook(path, read_only=True, data_only=True)
    start_raw = None
    for sheet in workbook.worksheets:
        label = str(sheet["A1"].value or "")
        if "Start time" in label or "开始时间" in label:
            start_raw = sheet["B1"].value
            break
    workbook.close()
    year = int(path.name[:4])
    events.append((path.name, parse_start(start_raw, year), start_raw))

rain_days_by_year: dict[int, set] = {}
rain_stations_by_year: dict[int, int] = {}
for path in sorted(RAIN_DIR.glob("*.xlsx")):
    if not re.match(r"\d{4}", path.name):
        continue
    year = int(path.name[:4])
    days = set()
    workbook = load_workbook(path, read_only=True, data_only=True)
    rain_stations_by_year[year] = len(workbook.worksheets)
    for sheet in workbook.worksheets:
        for row in sheet.iter_rows(min_row=3, max_col=1, values_only=True):
            value = row[0]
            if isinstance(value, datetime):
                days.add(value.date())
            elif isinstance(value, str):
                try:
                    days.add(datetime.fromisoformat(value[:10]).date())
                except ValueError:
                    pass
    workbook.close()
    rain_days_by_year[year] = days

valid = [(name, time) for name, time, _ in events if time is not None]
overlap = [(name, time) for name, time in valid if time.year in rain_days_by_year]
same_day = [
    (name, time)
    for name, time in overlap
    if time.date() in rain_days_by_year[time.year]
]
prior_72h_days = [
    (name, time)
    for name, time in overlap
    if any(
        (time.date() - timedelta(days=back)) in rain_days_by_year.get(
            (time.date() - timedelta(days=back)).year, set()
        )
        for back in range(4)
    )
]

print("event_workbooks", len(events))
print("parsed_event_start", len(valid))
print("event_years", sorted(Counter(t.year for _, t in valid).items()))
print("minute_rain_years", sorted(rain_days_by_year))
print("rain_sheets_per_year", sorted(rain_stations_by_year.items()))
print("events_with_rain_year", len(overlap))
print("events_with_any_record_on_event_day", len(same_day))
print("events_with_any_record_on_event_or_prior_3_days", len(prior_72h_days))
print("recent_event_starts", [(name, t.isoformat()) for name, t in valid if t.year >= 2017])
print("event_year_but_no_nearby_rain_day", [
    (name, t.isoformat())
    for name, t in overlap
    if (name, t) not in prior_72h_days
][:25])
