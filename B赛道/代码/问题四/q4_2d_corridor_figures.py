#!/usr/bin/env python
"""Chinese figures for the conditional downstream 2-D index (not flow depth)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
sys.path.insert(0, str(ROOT / "math-modeling-skill" / "tools" / "figure" / "scripts"))
import rasterio
from setup_style import setup_style
from export_figure import export_figure

sys.path.insert(0, str(Path(__file__).parent))
import q4_2d_corridor_projection as model

setup_style(journal="general", lang="zh")
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"],
                     "axes.unicode_minus": False})
OUT = ROOT / "figures"
DATA = model.OUT


def load_field(path):
    with rasterio.open(path) as ds:
        arr = ds.read(1).astype(float)
        arr[arr == ds.nodata] = np.nan
        return arr, ds.transform, ds.crs


def map_panel(ax, arr, affine, reach, port, title, *, vmin=0, vmax=.28):
    extent = [affine.c, affine.c + arr.shape[1] * affine.a,
              affine.f + arr.shape[0] * affine.e, affine.f]
    background = np.ma.masked_where(~np.isfinite(arr), np.ones_like(arr))
    ax.imshow(background, extent=extent, origin="upper", cmap="Greys", vmin=0, vmax=5,
              interpolation="nearest", zorder=0)
    shown = np.ma.masked_where(~np.isfinite(arr) | (arr < .003), arr)
    im = ax.imshow(shown, extent=extent, origin="upper", cmap="magma",
                   vmin=vmin, vmax=vmax, interpolation="nearest", zorder=1)
    xy = np.asarray(reach.coords)
    ax.plot(xy[:, 0], xy[:, 1], color="#44c4cf", lw=.65, alpha=.9, zorder=2)
    ax.scatter(xy[0, 0], xy[0, 1], color="#f5ca43", edgecolor="black", lw=.3,
               s=27, zorder=3)
    ax.scatter(port.x, port.y, color="#52d596", edgecolor="black", lw=.3,
               s=27, zorder=3)
    xmin, ymin, xmax, ymax = reach.bounds
    ax.set_xlim(xmin - 1000, xmax + 1000)
    ax.set_ylim(ymin - 1000, ymax + 1000)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def snapshots(reach, port):
    times = model.TIMES
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.2), layout="constrained")
    image = None
    for ax, time in zip(axes.flat, times):
        arr, affine, _ = load_field(DATA / f"二维条件强度_{time}秒.tif")
        image = map_panel(ax, arr, affine, reach, port, f"汇入口后 {time} 秒")
    cb = fig.colorbar(image, ax=axes, location="right", shrink=.78)
    cb.set_label("无量纲条件强度指数", fontsize=12)
    cb.ax.tick_params(labelsize=11)
    fig.suptitle("下游候选走廊的条件传播过程", fontsize=16)
    fig.text(.5, .01, "黄点为代理起点，绿点为口岸，灰色为候选搜索带。",
             ha="center", fontsize=11)
    base = OUT / "process_q4_2d_conditional_snapshots"
    export_figure(fig, str(base), formats=["svg", "png"], dpi=300,
                  size_inches=(9.2, 7.2), tight=False, grayscale_preview=False)
    preview = OUT / "preview"
    preview.mkdir(exist_ok=True)
    Image.open(base.with_suffix(".png")).convert("L").save(
        preview / (base.name + "_grayscale.png"))
    plt.close(fig)


def sensitivity(reach, port):
    rows = list(csv.DictReader((DATA / "二维条件宽度敏感性.csv").open(encoding="utf-8-sig")))
    widths = [int(float(row["transverse_sigma_m"])) for row in rows]
    areas = [float(row["conditional_active_area_km2"]) for row in rows]
    fill = [float(row["fill_dominated_fraction"]) for row in rows]
    fig = plt.figure(figsize=(9.2, 5.4), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[2.6, 1.1])
    image = None
    for i, width in enumerate(widths):
        ax = fig.add_subplot(gs[0, i])
        arr, affine, _ = load_field(DATA / f"二维条件强度_全时段峰值_宽度{width}.tif")
        image = map_panel(ax, arr, affine, reach, port, f"横向宽度 {width}", vmax=1)
    bx = fig.add_subplot(gs[1, :])
    xx = np.arange(len(widths))
    bx.bar(xx, areas, width=.5, color="#315e87")
    bx.set_xticks(xx, [str(w) for w in widths])
    bx.set_xlabel("假设横向宽度（米）", fontsize=12)
    bx.set_ylabel("条件指数面积（平方公里）", fontsize=12)
    bx.tick_params(labelsize=11)
    bx.grid(axis="y", alpha=.18)
    bx.set_axisbelow(True)
    for x, a, frac in zip(xx, areas, fill):
        bx.text(x, a + .25, f"{a:.2f}\n填洞主导 {frac:.1%}",
                ha="center", va="bottom", fontsize=12)
    bx.set_ylim(0, max(areas) * 1.25)
    bx.text(.01, .98, "面积按指数≥0.03计。",
            transform=bx.transAxes, va="top", fontsize=11,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9})
    cb = fig.colorbar(image, ax=fig.axes[:3], location="right", shrink=.68)
    cb.set_label("全时段峰值指数", fontsize=12)
    cb.ax.tick_params(labelsize=11)
    fig.suptitle("横向宽度假设决定条件指数覆盖范围", fontsize=16)
    base = OUT / "result_q4_2d_width_sensitivity"
    export_figure(fig, str(base), formats=["svg", "png"], dpi=300,
                  size_inches=(9.2, 5.4), tight=False, grayscale_preview=False)
    preview = OUT / "preview"
    preview.mkdir(exist_ok=True)
    Image.open(base.with_suffix(".png")).convert("L").save(
        preview / (base.name + "_grayscale.png"))
    plt.close(fig)


def main():
    with rasterio.open(model.DATA / "二维情景地形_8m含30m填洞_1500m.tif") as ds:
        reach, port = model.candidate_reach(ds.crs)
    snapshots(reach, port)
    sensitivity(reach, port)
    print(OUT / "process_q4_2d_conditional_snapshots.png")
    print(OUT / "result_q4_2d_width_sensitivity.png")


if __name__ == "__main__":
    main()
