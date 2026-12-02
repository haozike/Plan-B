"""Create a paper-ready screening plot of the KKN event-window waveform variability."""
from __future__ import annotations
import csv
from datetime import datetime
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.dates import DateFormatter, MinuteLocator

plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei"]
plt.rcParams["axes.unicode_minus"]=False

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"处理后数据"/"问题二"
SRC=BASE/"KKN事件窗逐秒描述.csv"

def main():
    with SRC.open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    rows=[r for r in rows if "2026-08-26T10:40:00"<=r["second_start_bjt"][:19]<"2026-08-26T11:05:00"]
    times=[datetime.fromisoformat(r["second_start_bjt"]).replace(tzinfo=None) for r in rows]
    values=np.array([float(r["velocity_std_source_units"]) for r in rows])
    baseline=np.median([v for t,v in zip(times,values) if t<datetime(2026,8,26,10,50)])
    detected=datetime(2026,8,26,10,52,29)
    fig,ax=plt.subplots(figsize=(9,3.8),layout="constrained")
    ax.plot(times,values,color="#174a7e",lw=.9)
    ax.axhline(10*baseline,color="#b66a20",ls="--",lw=1,label="事件前中位数的 10 倍（探索阈值）")
    ax.axvline(detected,color="#bd2f2f",ls=":",lw=1.3,label="首次越阈：北京时间 10:52:29")
    ax.set_yscale("log");ax.set_ylim(bottom=max(1e-4,values[values>0].min()/2))
    ax.set_ylabel("逐秒样本标准差（原文件单位）")
    ax.set_xlabel("2026 年 8 月 26 日北京时间")
    ax.xaxis.set_major_locator(MinuteLocator(interval=5))
    ax.xaxis.set_major_formatter(DateFormatter("%H:%M"))
    ax.grid(alpha=.25);ax.legend(loc="upper left",fontsize=8)
    ax.set_title("KKN 台站 BHZ 波形波动（单台站初筛）",fontsize=11)
    fig.savefig(BASE/"KKN事件窗波形波动.png",dpi=220)
    fig.savefig(BASE/"KKN事件窗波形波动.pdf")
    plt.close(fig)
    print(f"Wrote {BASE/'KKN事件窗波形波动.png'}")

if __name__=="__main__":main()
