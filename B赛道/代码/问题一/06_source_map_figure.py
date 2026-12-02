#!/usr/bin/env python
"""Draw the audited UNOSAT source envelope, historical glacier overlap, and initial point.

Run: python B赛道/代码/问题一/06_source_map_figure.py
The IKCEST point and UNOSAT polygon are independent interpretations, not surveyed ground truth.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
import matplotlib.pyplot as plt
from rasterio.warp import transform
from shapely.geometry import Point, shape
from shapely.ops import nearest_points


AUDIT_SCRIPT = Path(__file__).with_name("05_source_dhdt_audit.py")
spec = importlib.util.spec_from_file_location("source_audit", AUDIT_SCRIPT)
assert spec and spec.loader
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def draw_boundary(ax, geometry, **kwargs):
    if geometry.geom_type == "Polygon":
        geometries = [geometry]
    else:
        geometries = geometry.geoms
    first = True
    for part in geometries:
        x, y = part.exterior.xy
        ax.plot([v / 1000 for v in x], [v / 1000 for v in y],
                label=kwargs.get("label") if first else None,
                color=kwargs.get("color"), linewidth=kwargs.get("linewidth", 2),
                linestyle=kwargs.get("linestyle", "-"))
        first = False


def main() -> None:
    source_json, metadata = audit.read_polygon()
    source = shape(source_json)
    glacier_json, glacier_meta = audit.glacier_overlap(source_json, metadata["bbox_wgs84"], 6)
    glacier = shape(glacier_json)
    x, y = transform("EPSG:4326", "EPSG:32645", [85.54540], [28.28105])
    candidate = Point(x[0], y[0])
    on_source, on_candidate = nearest_points(source, candidate)

    plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 9, "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(6.3, 5.1), dpi=170)
    draw_boundary(ax, source, label=f"UNOSAT 源区解译面（{source.area/1e6:.2f} km²）", color="#b64328", linewidth=2.4)
    draw_boundary(ax, glacier, label=f"与 RGI6 冰川交集（{glacier_meta['glacier_overlap_km2']:.2f} km²）", color="#1787a2", linewidth=2)
    ax.scatter(candidate.x / 1000, candidate.y / 1000, marker="x", s=80, color="#222222", linewidths=2,
               label="IKCEST 初判点")
    ax.plot([on_source.x / 1000, on_candidate.x / 1000],
            [on_source.y / 1000, on_candidate.y / 1000],
            color="#666666", linestyle="--", linewidth=1.2,
            label=f"最近距离 {source.distance(candidate)/1000:.2f} km")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("UTM 45N 东坐标（km）")
    ax.set_ylabel("UTM 45N 北坐标（km）")
    ax.set_title("源区位置解译与历史冰川范围对照")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", fontsize=7.4, framealpha=0.95)
    fig.tight_layout()
    destination = ROOT / "论文" / "LaTeX论文" / "images" / "q1_source_audit.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)
    print(destination)


if __name__ == "__main__":
    main()
