"""Chinese-labeled map of HydroRIVERS candidate topology and UNOSAT extent."""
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
import rasterio
from rasterio.windows import from_bounds, transform as window_transform
from pyogrio import raw
from shapely import wkb
from shapely.geometry import box

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

SHAPE = next((ROOT / "外部数据" / "问题2").rglob("HydroRIVERS_v10_as.shp"))
GDB = ROOT / "外部数据" / "UNOSAT_FL20260826NPL" / "FL20260826NPL.gdb"
DEM = next((ROOT / "原始数据" / "附件").glob("（7）*/DEM.tif"))
OUT = ROOT / "处理后数据" / "问题二"
BBOX = (85.35, 28.25, 85.54, 28.35)
PORT = (85.37751083772079, 28.278553539886374)


def one(layer):
    _, _, geoms, _ = raw.read(GDB, layer=layer, force_2d=True)
    return wkb.loads(geoms[0])


def polygons(geometry):
    if geometry.geom_type == "Polygon":
        yield geometry
    elif geometry.geom_type == "MultiPolygon":
        yield from geometry.geoms


def main():
    result = json.loads((OUT / "HydroRIVERS源区口岸拓扑核验.json").read_text(encoding="utf-8"))
    route_ids = set(result["best_connected_candidate_by_endpoint_offset"]["reach_ids"])
    _, _, geoms, fields = raw.read(SHAPE, bbox=BBOX, columns=["HYRIV_ID"], force_2d=True)
    ids = fields[0]
    source = one("UNOSAT_Landsat9_20260826_DetachmentZone")
    flood = one("UNOSAT_Multisensor_20260826_20260828_FloodExtent").intersection(box(*BBOX))
    with rasterio.open(DEM) as ds:
        win = from_bounds(*BBOX, transform=ds.transform).round_offsets().round_lengths()
        dem = ds.read(1, window=win, masked=True)
        tr = window_transform(win, ds.transform)
    extent = (tr.c, tr.c + dem.shape[1] * tr.a, tr.f + dem.shape[0] * tr.e, tr.f)

    fig, ax = plt.subplots(figsize=(9.5, 5.5), layout="constrained")
    im = ax.imshow(dem, extent=extent, origin="upper", cmap="terrain", vmin=1700, vmax=6500)
    for poly in polygons(flood):
        ax.add_patch(MplPolygon(np.asarray(poly.exterior.coords), facecolor="#45bfc7", edgecolor="none", alpha=.30))
    for poly in polygons(source):
        ax.add_patch(MplPolygon(np.asarray(poly.exterior.coords), facecolor="#d94145", edgecolor="#9c2026", alpha=.55, lw=1))
    for rid, blob in zip(ids, geoms):
        if blob is None:
            continue
        line = wkb.loads(blob)
        xy = np.asarray(line.coords)
        if int(rid) in route_ids:
            color, lw, zorder = "#174ea6", 2.2, 4
        elif int(rid) == 40771761:
            color, lw, zorder = "#f59d24", 2.4, 5
        else:
            color, lw, zorder = "#4b5f65", .65, 2
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw, alpha=.88, zorder=zorder)
    ax.scatter(*PORT, marker="*", color="black", s=105, zorder=7)
    ax.set(xlim=(BBOX[0], BBOX[2]), ylim=(BBOX[1], BBOX[3]),
           xlabel="经度（°E）", ylabel="纬度（°N）",
           title="源区至口岸的河网空间关系")
    ax.legend(handles=[Patch(facecolor="#d94145", label="UNOSAT 宽源区"),
                       Patch(facecolor="#45bfc7", label="UNOSAT 洪水影响范围"),
                       Line2D([], [], color="#174ea6", lw=2.2, label="源区可达河网链"),
                       Line2D([], [], color="#f59d24", lw=2.4, label="口岸邻近的另一分支"),
                       Line2D([], [], marker="*", color="black", lw=0, label="口岸事件点")],
              fontsize=8, loc="upper left", framealpha=.9)
    fig.colorbar(im, ax=ax, label="DEM 高程（米）", shrink=.76)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "HydroRIVERS源区口岸拓扑核验.png", dpi=220)
    fig.savefig(OUT / "HydroRIVERS源区口岸拓扑核验.pdf")
    plt.close(fig)
    print("Saved Chinese-labeled topology map")


if __name__ == "__main__":
    main()
