"""Read the local uncompressed miniSEED velocity stream and audit real-time alarms."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import json

import numpy as np
from scipy.signal import butter, sosfilt


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "外部数据" / "问题3" / "KKN波形解压"
OUT = ROOT / "处理后数据" / "问题三" / "吉隆"
path = next(SRC.rglob("*velocity*.mseed"))
records = np.memmap(path, dtype="u1", mode="r").reshape(-1, 512)
counts = np.frombuffer(np.ascontiguousarray(records[:, 30:32]).tobytes(), dtype=">u2")
offsets = np.frombuffer(np.ascontiguousarray(records[:, 44:46]).tobytes(), dtype=">u2")
encodings = records[:, 52]
if not (np.all(offsets == 56) and np.all(encodings == 5) and np.all(counts[:-1] == 57)):
    raise ValueError("Unexpected miniSEED encoding/layout; this parser handles float64 512-byte records")
payload = np.ascontiguousarray(records[:, 56:512]).view(">f8").reshape(-1, 57)
values = np.asarray(payload, dtype=np.float64).ravel()[: - (57 - int(counts[-1]))]
if not np.isfinite(values).all():
    raise ValueError("Non-finite waveform samples")

year = int.from_bytes(records[0, 20:22], "big")
doy = int.from_bytes(records[0, 22:24], "big")
first_utc = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(
    days=doy - 1, hours=int(records[0, 24]), minutes=int(records[0, 25]), seconds=int(records[0, 26])
)
fs = 50
if len(values) % fs:
    values = values[: len(values) - len(values) % fs]

# 因果滤波：时刻t的结果不使用其后的样本。
sos = butter(4, [0.5, 8.0], btype="bandpass", fs=fs, output="sos")
filtered = sosfilt(sos, values)
rms = np.sqrt(np.mean(filtered.reshape(-1, fs) ** 2, axis=1))
times = np.arange(len(rms), dtype=np.int64)


def sec_at(utc: datetime) -> int:
    return round((utc - first_utc).total_seconds())


cal_start = sec_at(datetime(2026, 8, 25, tzinfo=timezone.utc))
cal_end = sec_at(datetime(2026, 8, 26, tzinfo=timezone.utc))
target_start = sec_at(datetime(2026, 8, 26, 2, 45, tzinfo=timezone.utc))
target_end = sec_at(datetime(2026, 8, 26, 3, 10, tzinfo=timezone.utc))
cal = rms[cal_start:cal_end]
q9999 = float(np.quantile(cal, 0.9999))
threshold = float(cal.max())


def get_hits(level: float) -> np.ndarray:
    above = rms > level
    return np.flatnonzero(above[2:] & above[1:-1] & above[:-2]) + 2


hits = get_hits(threshold)
later_hits = hits[(hits >= target_start) & (hits < target_end)]
first_after_utc = first_utc + timedelta(seconds=int(later_hits[0])) if len(later_hits) else None
false_hits = hits[(hits >= cal_end) & (hits < target_start)]
false_before_target = int(len(false_hits))


def as_bjt(utc: datetime | None) -> str | None:
    return utc.astimezone(timezone(timedelta(hours=8))).isoformat() if utc else None


alternatives = []
for label, level in [("q99.9", float(np.quantile(cal, .999))), ("q99.99", float(np.quantile(cal, .9999))), ("baseline_max", threshold), ("2x_baseline_max", threshold * 2)]:
    h = get_hits(level)
    earlier = h[(h >= cal_end) & (h < target_start)]
    later = h[(h >= target_start) & (h < target_end)]
    alternatives.append({"threshold": label, "level": level, "earlier_crossing_seconds": len(earlier), "first_event_window_crossing_bjt": as_bjt(first_utc + timedelta(seconds=int(later[0]))) if len(later) else None})


result = {
    "file": path.name,
    "first_utc": first_utc.isoformat(),
    "sample_rate_hz": fs,
    "samples": len(values),
    "filter": "causal 4th-order Butterworth 0.5-8 Hz; 1-s RMS",
    "threshold_from_2026_08_25_utc": {
        "q99_9": float(np.quantile(cal, 0.999)),
        "q99_99": q9999,
        "max": float(cal.max()),
    },
    "rule": "three consecutive 1-s RMS above the previous-day maximum; threshold fixed before the event",
    "false_crossing_seconds_from_2026_08_26_00_utc_before_02_45_utc": false_before_target,
    "first_earlier_crossing_bjt": as_bjt(first_utc + timedelta(seconds=int(false_hits[0]))) if len(false_hits) else None,
    "first_crossing_after_02_45_utc_bjt": as_bjt(first_after_utc),
    "event_window_peak_rms": float(rms[target_start:target_end].max()),
    "event_peak_vs_threshold": float(rms[target_start:target_end].max() / threshold),
    "threshold_sensitivity": alternatives,
}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "kkn_causal_detection_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
