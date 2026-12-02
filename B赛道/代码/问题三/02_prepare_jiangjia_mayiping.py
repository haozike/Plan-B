"""Prepare event times and Mayiping rainfall from the downloaded source sheets.

Event times are observation-section arrival, not source initiation.
The rain files do not provide a complete instrument uptime log, so negative
hours must be treated as candidate non-events, not verified absence.
"""

from datetime import datetime, time
from pathlib import Path
import csv
import re

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "外部数据" / "问题3" / "蒋家沟"
OUTPUT = ROOT / "处理后数据" / "问题三" / "蒋家沟"
EVENT_DIR = SOURCE / "Kinematic data of debris flow at Jiangjia Ravine"
RAIN_DIR = SOURCE / (
    "Rainfall_data_measured_at_minute_interval_at_Jiangjia_Ravine_and_Xiaojiang_River_Catchment"
)


def parse_start(value: object, year: int) -> datetime | None:
    parts = [int(v) for v in re.findall(r"\d+", str(value))]
    if parts and parts[0] == year:
        parts = parts[1:]
    if len(parts) < 4:
        return None
    try:
        second = parts[4] if len(parts) >= 5 else 0
        return datetime(year, parts[0], parts[1], parts[2], parts[3], second)
    except ValueError:
        return None


def parse_rain_time(date_value: object, time_value: object) -> datetime | None:
    if isinstance(date_value, datetime):
        day = date_value.date()
    else:
        try:
            day = datetime.fromisoformat(str(date_value)[:10]).date()
        except ValueError:
            return None
    if isinstance(time_value, datetime):
        clock = time_value.time()
    elif isinstance(time_value, time):
        clock = time_value
    else:
        text = str(time_value)
# 2007年前部分记录为10分钟累计量，归于记录区间末。
        if "-" in text:
            text = text.split("-", 1)[1]
        match = re.search(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", text)
        if not match:
            return None
        try:
            clock = time(int(match[1]), int(match[2]), int(match[3] or 0))
        except ValueError:
            return None
    return datetime.combine(day, clock)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


events = []
event_files = sorted(EVENT_DIR.rglob("*.xlsx")) + sorted(SOURCE.glob("20250*.xlsx"))
for path in event_files:
    if not re.fullmatch(r"\d{6}\.xlsx", path.name):
        continue
    workbook = load_workbook(path, read_only=True, data_only=True)
    raw = None
    for sheet in workbook.worksheets:
        label = str(sheet["A1"].value or "")
        if "Start time" in label or "开始时间" in label:
            raw = sheet["B1"].value
            break
    workbook.close()
    year = int(path.name[:4])
    parsed = parse_start(raw, year)
    events.append(
        {
            "event_id": path.stem,
            "arrival_time_bjt": parsed.isoformat(sep=" ") if parsed else "",
            "source_raw": raw,
            "source_file": str(path.relative_to(SOURCE)),
        }
    )

rain = []
years_with_mayiping = []
rain_files = sorted(RAIN_DIR.glob("*.xlsx")) + [
    path for path in SOURCE.glob("*.xlsx")
    if "Rainfall in 2025.xlsx" in path.name and "Daily" not in path.name
]
for path in rain_files:
    if not path.name[:4].isdigit() or int(path.name[:4]) < 1998:
        continue
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheets = [sheet for sheet in workbook.worksheets if "Mayiping" in sheet.title]
    if len(sheets) == 1:
        years_with_mayiping.append(int(path.name[:4]))
        sheet = sheets[0]
        for row in sheet.iter_rows(min_row=3, max_col=3, values_only=True):
            at = parse_rain_time(row[0], row[1])
            value = row[2]
            if at and isinstance(value, (int, float)) and value >= 0:
                rain.append(
                    {
                        "time_bjt": at.isoformat(sep=" "),
                        "rain_mm": float(value),
                        "year": at.year,
                    }
                )
    workbook.close()

rain.sort(key=lambda row: row["time_bjt"])
write_csv(
    OUTPUT / "jiangjia_event_arrivals.csv",
    events,
    ["event_id", "arrival_time_bjt", "source_raw", "source_file"],
)
write_csv(
    OUTPUT / "mayiping_rain_observations.csv",
    rain,
    ["time_bjt", "rain_mm", "year"],
)
print("events", len(events), "mayiping_rain_rows", len(rain))
print("mayiping_years", years_with_mayiping)
print("rain_range", rain[0]["time_bjt"], rain[-1]["time_bjt"])
