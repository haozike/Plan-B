#!/usr/bin/env python
"""Map audited candidate corridor beside the Q4 model's distance-only sections.

The 14.2 km Lende Khola segment has no audited upstream geographic endpoint here.
Only the port is located on the map; intermediate model sections are schematic.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon as MplPolygon
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
sys.path.insert(0, str(ROOT / "utils"))
sys.path.insert(0, str(ROOT / "math-modeling-skill" / "tools" / "figure" / "scripts"))
import rasterio
from rasterio.windows import from_bounds, transform as window_transform
from pyogrio import raw
from shapely import wkb
from shapely.geometry import box
from setup_style import setup_style
from export_figure import export_figure

setup_style(journal="general", lang="zh")
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
                     "axes.unicode_minus": False})

SHAPE = next((ROOT / "外部数据" / "问题2").rglob("HydroRIVERS_v10_as.shp"))
GDB = ROOT / "外部数据" / "UNOSAT_FL20260826NPL" / "FL20260826NPL.gdb"
DEM = next((ROOT / "原始数据" / "附件").glob("（7）*/DEM.tif"))
TOPOLOGY = ROOT / "处理后数据" / "问题二" / "HydroRIVERS源区口岸拓扑核验.json"
OUT = ROOT / "figures"
BBOX = (85.35, 28.25, 85.54, 28.35)
PORT = (85.37751083772079, 28.278553539886374)
MODEL_SECTIONS_KM = [0.00, 3.55, 7.10, 10.65, 14.20]


def first_feature(layer: str):
    _, _, geometries, _ = raw.read(GDB, layer=layer, force_2d=True)
    return wkb.loads(geometries[0])


def polygons(geometry):
    if geometry.geom_type == "Polygon":
        yield geometry
    elif geometry.geom_type == "MultiPolygon":
        yield from geometry.geoms


def main() -> None:
    audit = json.loads(TOPOLOGY.read_text(encoding="utf-8"))
    candidate = audit["best_connected_candidate_by_endpoint_offset"]
    route_ids = set(candidate["reach_ids"])
    reach_length = candidate["path_length_km_sum"]
    _, _, geometries, fields = raw.read(SHAPE, bbox=BBOX, columns=["HYRIV_ID"], force_2d=True)
    ids = fields[0]
    source = first_feature("UNOSAT_Landsat9_20260826_DetachmentZone")
    flood = first_feature("UNOSAT_Multisensor_20260826_20260828_FloodExtent").intersection(box(*BBOX))

    with rasterio.open(DEM) as ds:
        window = from_bounds(*BBOX, transform=ds.transform).round_offsets().round_lengths()
        dem = ds.read(1, window=window, masked=True)
        transform = window_transform(window, ds.transform)
    stride = 4  # 矢量等高线保留地理背景，避免在SVG中嵌入栅格。
    data = dem[::stride, ::stride]
    cols = np.arange(data.shape[1]) * stride
    rows = np.arange(data.shape[0]) * stride
    lon = transform.c + (cols + 0.5) * transform.a
    lat = transform.f + (rows + 0.5) * transform.e

    fig = plt.figure(figsize=(7.1, 5.3), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[3.30, 1.30])
    ax = fig.add_subplot(gs[0])
    levels = np.arange(1500, 7001, 500)
    terrain = ax.contourf(lon, lat, data, levels=levels, cmap="terrain", extend="both")
    for poly in polygons(flood):
        ax.add_patch(MplPolygon(np.asarray(poly.exterior.coords),
                                facecolor="#55bdca", edgecolor="none", alpha=0.30, zorder=2))
    for poly in polygons(source):
        ax.add_patch(MplPolygon(np.asarray(poly.exterior.coords),
                                facecolor="#d44842", edgecolor="#9e2726", alpha=0.62, lw=0.65, zorder=5))
    for rid, blob in zip(ids, geometries):
        if blob is None:
            continue
        line = wkb.loads(blob)
        xy = np.asarray(line.coords)
        selected = int(rid) in route_ids
        ax.plot(xy[:, 0], xy[:, 1], color="#194e9d" if selected else "#616f73",
                lw=1.95 if selected else 0.40, alpha=0.95 if selected else 0.62,
                zorder=4 if selected else 3)
    ax.scatter(*PORT, marker="*", s=78, color="black", zorder=7)
    ax.annotate("口岸", PORT, xytext=(5, -11), textcoords="offset points", fontsize=7.5,
                ha="left", va="top", color="black")
    ax.set(xlim=(BBOX[0], BBOX[2]), ylim=(BBOX[1], BBOX[3]),
           xlabel="经度（°E）", ylabel="纬度（°N）",
           title=f"上图：地形、灾后解译与候选河网链（约{reach_length:.2f} km）")
    ax.legend(handles=[Patch(facecolor="#d44842", alpha=.62, label="卫星解译宽源区"),
                       Patch(facecolor="#55bdca", alpha=.45, label="卫星解译洪水影响范围"),
                       Line2D([], [], color="#194e9d", lw=2, label="区域河网候选链"),
                       Line2D([], [], marker="*", color="black", lw=0, label="口岸事件点")],
              loc="upper left", fontsize=7.2, framealpha=.93, ncol=2)
    cb = fig.colorbar(terrain, ax=ax, fraction=.035, pad=.015, shrink=.88)
    cb.set_label("地面高程（m）")
    ax.text(.99, .02, "已核对河网连通与地形覆盖；实际泥石流沟槽待核实",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .82, "pad": 2})

    bx = fig.add_subplot(gs[1])
    bx.set_xlim(-.2, 14.6)
    bx.set_ylim(-.95, .78)
    bx.axis("off")
    bx.set_title("下图：问题四14.2 km模型坐标与输出断面（示意）", loc="left", fontsize=9)
    bx.annotate("", xy=(14.2, 0), xytext=(0, 0),
                arrowprops={"arrowstyle": "->", "lw": 1.4, "color": "#194e9d"})
    section_names = ["入口", "断面一", "断面二", "断面三", "口岸"]
    for name, distance in zip(section_names, MODEL_SECTIONS_KM):
        bx.plot([distance, distance], [-.10, .11], color="#194e9d", lw=1.15)
        bx.text(distance, .20, name, ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        bx.text(distance, -.20, f"{distance:g} km", ha="center", va="top", fontsize=7.7)
    bx.text(7.1, -.54, "入口与中间断面无实测坐标；口岸对应上图黑星。",
            ha="center", va="top", fontsize=7.3)
    bx.text(7.1, -.75, "上图为源区至口岸候选总链；下图为文献传播段的模型距离，两者不可互换。",
            ha="center", va="top", fontsize=7.3)

    OUT.mkdir(exist_ok=True)
    stem = OUT / "process_q4_spatial_context"
    export_figure(fig, str(stem), formats=["svg", "png"], dpi=300,
                  size_inches=(7.1, 5.3), grayscale_preview=True)
    preview = OUT / "preview"
    preview.mkdir(exist_ok=True)
    gray = OUT / f"{stem.name}_grayscale.png"
    if gray.exists():
        gray.replace(preview / gray.name)
    plt.close(fig)
    print(f"Wrote {stem}.svg and {stem}.png")


if __name__ == "__main__":
    main()
