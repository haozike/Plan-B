#!/usr/bin/env python
"""Download public post-event Sentinel-2 SCL and audit Q1 source visibility.

Run: python B赛道/代码/问题一/20_post_event_scl_audit.py
SCL is a visibility screen only, not a mapped failure polygon.
AI-assisted draft; team review required for competition use.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
B = HERE.parents[1]
sys.path.insert(0, str(B / "环境" / "b_deps"))


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


source_audit = load_module("source_audit", "05_source_dhdt_audit.py")
scl_audit = load_module("scl_audit", "07_sentinel_scl_audit.py")
DATA = B / "外部数据" / "Sentinel2_STAC"
CATALOG = DATA / "earth_search_20260828_0930.json"
SCL_DIR = DATA / "scl_post"
OUT = B / "处理后数据" / "问题一" / "14_较晚灾后影像可视性"
URL = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items"
PARAMS = {"bbox": "85.50,28.27,85.56,28.31",
          "datetime": "2026-08-28T00:00:00Z/2026-09-30T23:59:59Z", "limit": 100}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_catalog() -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    if not CATALOG.exists():
        response = requests.get(URL, params=PARAMS, timeout=45)
        response.raise_for_status()
        result = response.json()
        if result.get("type") != "FeatureCollection":
            raise ValueError("Invalid STAC response")
        CATALOG.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def download_scl(feature: dict) -> Path:
    scene_id = feature["id"]
    if "45RUM" not in scene_id:
        raise ValueError(f"Unexpected tile: {scene_id}")
    href = feature["assets"]["scl"]["href"]
    if urlparse(href).hostname != "sentinel-cogs.s3.us-west-2.amazonaws.com":
        raise ValueError(f"Unexpected SCL asset host: {href}")
    SCL_DIR.mkdir(parents=True, exist_ok=True)
    output = SCL_DIR / f"{scene_id}_SCL.tif"
    if not output.exists():
        part = output.with_suffix(".tif.part")
        response = requests.get(href, timeout=90, stream=True)
        response.raise_for_status()
        with part.open("wb") as stream:
            for chunk in response.iter_content(1024 * 1024):
                stream.write(chunk)
        part.replace(output)
    return output


def main() -> None:
    catalog = get_catalog()
    if catalog.get("numberMatched", catalog.get("context", {}).get("matched")) != len(catalog["features"]):
        raise ValueError("STAC pagination needed; do not treat this as all scenes")
    source, source_info = source_audit.read_polygon()
    ice, ice_info = source_audit.glacier_overlap(source, source_info["bbox_wgs84"], 6)
    before_id = "S2B_45RUM_20260824_0_L2A"
    before = DATA / "scl" / f"{before_id}_SCL.tif"
    rows = []
    for feature in sorted(catalog["features"], key=lambda x: x["properties"]["datetime"]):
        path = download_scl(feature)
        scene_utc = datetime.fromisoformat(feature["properties"]["datetime"].replace("Z", "+00:00"))
        scene_bjt = scene_utc.astimezone(timezone(timedelta(hours=8)))
        for name, polygon in (("UNOSAT宽源区", source), ("UNOSAT与RGI6冰川交集", ice)):
            visibility = scl_audit.audit_file(path, polygon)
            paired = scl_audit.pairwise_visibility(before, path, polygon)
            rows.append({
                "scene_id": feature["id"], "scene_time_utc": scene_utc.isoformat(),
                "scene_time_bjt": scene_bjt.isoformat(), "geometry": name,
                "scene_wide_cloud_percent": feature["properties"].get("eo:cloud_cover"),
                "polygon_pixels": visibility["polygon_pixels"],
                "strict_clear_non_snow_fraction": visibility["clear_non_snow_fraction"],
                "cloud_fraction": visibility["cloud_fraction"],
                "shadow_fraction": visibility["shadow_fraction"],
                "snow_ice_fraction": visibility["snow_ice_fraction"],
                "paired_strict_clear_pixels": paired["both_strict_clear_pixels"],
                "paired_strict_clear_fraction": paired["both_strict_clear_fraction"],
                "paired_inclusive_fraction": paired["both_inclusive_eligible_fraction"],
                "scl_sha256": sha256(path),
            })
    OUT.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "post_event_scl_visibility.csv", index=False, encoding="utf-8-sig")
    old = pd.read_csv(B / "处理后数据" / "问题一" / "05_源区灾前后影像遮挡核查" / "pairwise_visibility.csv")
    benchmark = old.loc[old.before_scene.eq(before_id) & old.geometry.eq("UNOSAT宽源区")].iloc[0]
    best = result.loc[result.geometry.eq("UNOSAT宽源区")].sort_values(
        "paired_strict_clear_fraction", ascending=False).iloc[0]
    manifest = {
        "query_url": URL, "query_parameters": PARAMS, "catalog_sha256": sha256(CATALOG),
        "number_matched": len(catalog["features"]), "pre_event_scene": before_id,
        "pre_event_scl_sha256": sha256(before),
        "old_2026_08_27_paired_strict_fraction": float(benchmark.both_strict_clear_fraction),
        "best_post_scene": best.scene_id, "best_post_paired_strict_fraction": float(best.paired_strict_clear_fraction),
        "interpretation": "SCL classes 4-6 in both scenes, pixel-center in UNOSAT broad polygon. Later image may show subsequent change; no actual failure boundary is mapped by this audit.",
        "class_definitions": scl_audit.CLASS_NAMES,
        "source_polygon": source_info, "rgi6_overlap": ice_info,
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("scenes", len(catalog["features"]), "best", best.scene_id,
          "old paired", round(float(benchmark.both_strict_clear_fraction), 4),
          "best paired", round(float(best.paired_strict_clear_fraction), 4))
    print(result.loc[result.geometry.eq("UNOSAT宽源区"),
                     ["scene_id", "strict_clear_non_snow_fraction", "paired_strict_clear_fraction",
                      "cloud_fraction", "shadow_fraction", "snow_ice_fraction"]].to_string(index=False))


if __name__ == "__main__":
    main()
