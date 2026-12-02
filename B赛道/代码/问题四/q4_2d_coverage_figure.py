#!/usr/bin/env python
"""Plot spatial evidence and the usable fraction of acquired high-resolution DSM."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon as MplPolygon
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
sys.path.insert(0, str(ROOT / "math-modeling-skill" / "tools" / "figure" / "scripts"))
from rasterio.warp import transform as crs_transform
from shapely.geometry import shape, Point
from shapely.ops import substring, transform
from setup_style import setup_style
from export_figure import export_figure

setup_style(journal="general", lang="zh")
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"],
                     "axes.unicode_minus": False})
GEO = ROOT / "处理后数据" / "问题四" / "二维数据补充"
EXT = ROOT / "外部数据" / "问题4_二维准备" / "geo-pera"
PORT = Point(85.37751083772079, 28.278553539886374)


def to_utm(x, y, z=None):
    xx, yy = crs_transform("EPSG:4326", "EPSG:32645", x, y)
    return (xx, yy) if z is None else (xx, yy, z)


def to_wgs(x, y, z=None):
    xx, yy = crs_transform("EPSG:32645", "EPSG:4326", x, y)
    return (xx, yy) if z is None else (xx, yy, z)


def only_geometry(path: Path):
    return shape(json.loads(path.read_text(encoding="utf-8"))["features"][0]["geometry"])


def plot_line(ax, geom, **kwargs):
    for part in getattr(geom, "geoms", [geom]):
        xy = np.asarray(part.coords)
        ax.plot(xy[:, 0], xy[:, 1], **kwargs)


def main():
    audit = json.loads((GEO / "二维数据补充审计.json").read_text(encoding="utf-8"))
    source = only_geometry(GEO / "UNOSAT_解译宽源区.geojson")
    hydro = only_geometry(GEO / "HydroRIVERS_候选河网链.geojson")
    independent = only_geometry(EXT / "river_centerline.geojson")
    indep_utm = transform(to_utm, independent)
    port_utm = transform(to_utm, PORT)
    upstream = transform(to_wgs, substring(indep_utm, 0, indep_utm.project(port_utm)))
    b = audit["post_event_dsm"]["bounds_utm45n"]
    corners_x = [b[0], b[2], b[2], b[0]]
    corners_y = [b[1], b[1], b[3], b[3]]
    dsm_x, dsm_y = crs_transform("EPSG:32645", "EPSG:4326", corners_x, corners_y)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.2, 4.0),
                                 gridspec_kw={"width_ratios": [1.42, 1]}, layout="constrained")
    ax.add_patch(MplPolygon(np.column_stack([dsm_x, dsm_y]), closed=True,
                            facecolor="#b0b8bd", edgecolor="#4b5255", alpha=.26,
                            hatch="///", lw=1, zorder=1))
    for poly in getattr(source, "geoms", [source]):
        ax.add_patch(MplPolygon(np.asarray(poly.exterior.coords), closed=True,
                                facecolor="#d55c51", edgecolor="#a03a34", alpha=.65, zorder=4))
    plot_line(ax, hydro, color="#1c5a91", lw=1.8, zorder=3)
    plot_line(ax, upstream, color="#d0852e", lw=1.7, linestyle="--", zorder=5)
    ax.scatter(*independent.coords[0], color="#8b4700", marker="o", s=25, zorder=6)
    ax.scatter(PORT.x, PORT.y, color="black", marker="*", s=80, zorder=6)
    ax.annotate("口岸", (PORT.x, PORT.y), xytext=(-23, -12), textcoords="offset points", fontsize=8)
    ax.annotate("独立线起点", independent.coords[0], xytext=(5, -13), textcoords="offset points", fontsize=8)
    ax.set(xlim=(85.35, 85.54), ylim=(28.25, 28.35), xlabel="经度（°E）",
           ylabel="纬度（°N）", title="流路与源区证据对照")
    ax.grid(alpha=.18)
    ax.legend(handles=[Patch(facecolor="#d55c51", alpha=.65, label="卫星解译宽源区"),
                       Line2D([], [], color="#1c5a91", lw=2, label="区域河网候选链"),
                       Line2D([], [], color="#d0852e", lw=2, ls="--", label="独立重建中心线"),
                       Patch(facecolor="#b0b8bd", edgecolor="#4b5255", hatch="///",
                             alpha=.26, label="0.5 m灾后地形矩形范围")],
              fontsize=7.5, loc="upper left", framealpha=.93)
    ax.text(.98, .02, "矩形内有大量云遮挡缺测", ha="right", va="bottom",
            transform=ax.transAxes, fontsize=7.5,
            bbox={"facecolor": "white", "alpha": .88, "edgecolor": "none"})

    d = audit["post_event_dsm"]
    values = [d["measured_pixel_fraction_full_raster"],
              d["port_1km_box_measured_pixel_fraction"],
              d["independent_route_inside_footprint_measured_fraction_10m"],
              d["independent_route_to_port_measured_fraction_10m"]]
    labels = ["整幅地形", "口岸周围1 km", "矩形内流路线", "上游至口岸全线"]
    yy = np.arange(len(labels))
    bx.barh(yy, np.array(values) * 100, color=["#848e94", "#2e8277", "#d0852e", "#b4524a"])
    bx.set_yticks(yy, labels)
    bx.invert_yaxis()
    bx.set_xlim(0, 100)
    bx.set_xlabel("有效实测采样比例（%）")
    bx.set_title("0.5 m灾后地形有效覆盖")
    bx.grid(axis="x", alpha=.2)
    bx.set_axisbelow(True)
    for i, value in enumerate(values):
        bx.text(value * 100 + 1, i, f"{value * 100:.1f}%", va="center", fontsize=8)
    bx.text(.02, -.22, "源区在该地形范围外；此图不能证明全程二维地形已备齐。",
            transform=bx.transAxes, ha="left", va="top", fontsize=8)

    out = ROOT / "figures" / "process_q4_2d_data_coverage"
    export_figure(fig, str(out), formats=["svg", "png"], dpi=300,
                  size_inches=(8.2, 4.0), grayscale_preview=True)
    gray = out.with_name(out.name + "_grayscale.png")
    preview = out.parent / "preview"
    preview.mkdir(exist_ok=True)
    if gray.exists():
        gray.replace(preview / gray.name)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
