"""Map the UNOSAT interpreted source and flood extent over the contest DEM."""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon,Patch
import numpy as np

plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei"]
plt.rcParams["axes.unicode_minus"]=False

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"环境"/"b_deps"))
import rasterio  # noqa: E402
from rasterio.windows import from_bounds,transform as win_transform  # noqa: E402
from pyogrio import raw  # noqa: E402
from shapely import wkb  # noqa: E402
from shapely.geometry import box  # noqa: E402

DEM=next((ROOT/"原始数据"/"附件").glob("（7）*/DEM.tif"))
GDB=ROOT/"外部数据"/"UNOSAT_FL20260826NPL"/"FL20260826NPL.gdb"
OUT=ROOT/"处理后数据"/"问题二"
BBOX=(85.35,28.25,85.54,28.35)

def read_layer(name):
    _,_,geoms,_=raw.read(GDB,layer=name,force_2d=True)
    if len(geoms)!=1:raise ValueError(f"Expected one geometry in {name}")
    return wkb.loads(geoms[0])

def polygons(geom):
    if geom.geom_type=="Polygon":yield geom
    elif geom.geom_type=="MultiPolygon":yield from geom.geoms

def main():
    source=read_layer("UNOSAT_Landsat9_20260826_DetachmentZone")
    flood=read_layer("UNOSAT_Multisensor_20260826_20260828_FloodExtent").intersection(box(*BBOX))
    with rasterio.open(DEM) as ds:
        w=from_bounds(*BBOX,transform=ds.transform).round_offsets().round_lengths()
        z=ds.read(1,window=w,masked=True)
        tr=win_transform(w,ds.transform)
    ext=(tr.c,tr.c+z.shape[1]*tr.a,tr.f+z.shape[0]*tr.e,tr.f)
    fig,ax=plt.subplots(figsize=(9,5.4),layout="constrained")
    im=ax.imshow(z,extent=ext,origin="upper",cmap="terrain",vmin=1700,vmax=6500)
    for part in polygons(flood):
        xy=np.asarray(part.exterior.coords)
        ax.add_patch(MplPolygon(xy,facecolor="#24bed0",edgecolor="#007d91",alpha=.45,lw=.5))
    for part in polygons(source):
        xy=np.asarray(part.exterior.coords)
        ax.add_patch(MplPolygon(xy,facecolor="#d63636",edgecolor="#951c1c",alpha=.65,lw=1.2))
    ax.scatter([85.37751083772079],[28.278553539886374],marker="*",s=90,color="#131313",zorder=5)
    ax.scatter([85.515],[28.271],marker="x",s=70,color="#e88f12",lw=2,zorder=5)
    ax.set_xlim(BBOX[0],BBOX[2]);ax.set_ylim(BBOX[1],BBOX[3])
    ax.set_xlabel("经度（°E）");ax.set_ylabel("纬度（°N）")
    ax.set_title("UNOSAT 解译源区与影响范围（DEM 叠加）",fontsize=11)
    ax.legend(handles=[Patch(facecolor="#d63636",edgecolor="#951c1c",label="宽源区解译范围"),
                       Patch(facecolor="#24bed0",edgecolor="#007d91",label="洪水影响范围"),
                       plt.Line2D([],[],marker="*",linestyle="",color="#131313",label="TPDC 事件点"),
                       plt.Line2D([],[],marker="x",linestyle="",color="#e88f12",label="目录候选点")],
              loc="upper left",fontsize=8,framealpha=.9)
    fig.colorbar(im,ax=ax,label="DEM 高程（米）",shrink=.75)
    OUT.mkdir(parents=True,exist_ok=True)
    fig.savefig(OUT/"UNOSAT源区与影响范围_DEM叠加.png",dpi=220)
    fig.savefig(OUT/"UNOSAT源区与影响范围_DEM叠加.pdf")
    plt.close(fig)
    print(f"Saved map to {OUT}")

if __name__=="__main__":main()
