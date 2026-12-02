#!/usr/bin/env python
"""Create Q4 raw/process/result candidate figures from the routing model outputs."""
from __future__ import annotations
import csv, json, sys, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm
from matplotlib.patches import Patch
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / 'math-modeling-skill'
OUT = ROOT / 'figures'
RES = ROOT / '结果' / '问题四'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'utils'))
sys.path.insert(0, str(SKILL / 'tools' / 'figure' / 'scripts'))
from setup_style import setup_style
from export_figure import export_figure
setup_style(journal='general', lang='zh')
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC','DejaVu Sans'], 'axes.unicode_minus':False})

summary = json.loads((RES/'q4_full_summary.json').read_text(encoding='utf-8'))
sc = pd.read_csv(RES/'q4_scenario_results.csv')
hy = pd.read_csv(RES/'q4_route_hydrographs.csv')
bal = pd.read_csv(RES/'q4_volume_balance.csv')
base_speed = summary['mean_speed_m_s']
base_vol = summary['volume_m3']
base_dur = summary['input_duration_s']


def finish(fig, name, size=(6.8,4.4)):
    export_figure(fig, str(OUT/name), formats=['svg','png'], dpi=300, size_inches=size, grayscale_preview=True)
    preview=OUT/'preview'; preview.mkdir(exist_ok=True)
    gray=OUT/f'{name}_grayscale.png'
    if gray.exists(): gray.replace(preview/gray.name)
    plt.close(fig)

# 数据来源与证据图
fig, axs = plt.subplots(2,2,figsize=(6.8,4.2))
items=[('可动体积',36,'Mm³','#0072B2'),('传播段长度',14.2,'km','#009E73'),
       ('传播历时',350,'s','#E69F00'),('口岸峰值流量',2.46,'$10^5$ m³/s','#CC79A7')]
for ax,(label,value,unit,color) in zip(axs.flat,items):
    ax.barh([0],[value],color=color,height=.5); ax.set_yticks([])
    ax.set_xlim(0,value*1.25); ax.set_xlabel(unit); ax.set_title(label,loc='left')
    ax.text(value,0,f'  {value:g}',va='center',fontsize=9)
    ax.spines[['top','right','left']].set_visible(False)
fig.suptitle('同事件研究给出的基准约束',y=1.02)
finish(fig,'raw_q4_event_constraints')

fig, axs = plt.subplots(1,3,figsize=(6.8,3.1),sharey=True)
for ax,v in zip(axs,[18e6,36e6,54e6]):
    subset=sc[sc.volume_m3==v].drop_duplicates('duration_s').sort_values('duration_s')
    ax.plot(subset.duration_s,subset.source_peak_m3_s/1e6,marker='o',color='#0072B2')
    ax.set_title(f'活动体积：{v/1e6:.0f} Mm³'); ax.set_xlabel('源项历时（s）')
    ax.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('入口峰值流量（$10^6$ m³/s）')
fig.suptitle('体积—源项历时共同决定入口洪峰',y=1.04)
finish(fig,'raw_q4_source_scenarios')

fig, axs = plt.subplots(1,3,figsize=(6.8,3.0))
param_labels=['活动体积（Mm³）','源项历时（s）','平均速度（m/s）']
sets=[[18,36,54],[base_dur/2,base_dur,base_dur*2],[40,base_speed,50]]
for ax,lab,vals in zip(axs,param_labels,sets):
    ax.scatter(vals,[0]*len(vals),s=75,color='#0072B2',edgecolor='black',linewidth=.4,zorder=3)
    ax.set_yticks([]); ax.set_title(lab); ax.grid(axis='x',alpha=.2); ax.spines[['top','right','left']].set_visible(False)
fig.suptitle('27 组参数情景的取值设计',y=1.04)
finish(fig,'raw_q4_parameter_design')

# 过程图
fig, ax = plt.subplots(figsize=(6.8,4.2))
for x in [0.0, 3.55, 7.10, 10.65, 14.20]:
    d=hy[(hy.distance_km==x)&(hy.speed_m_s==base_speed)]
    ax.plot(d.time_s,d.discharge_m3_s/1e6,label=f'{x:.1f} km')
ax.set(xlim=(0,700),xlabel='汇入口后时间（s）',ylabel='断面流量（$10^6$ m³/s）',title='基准情景的沿程流量时移与展宽')
ax.legend(ncol=3,frameon=False); ax.spines[['top','right']].set_visible(False)
finish(fig,'process_q4_hydrograph_routing')

fig, ax = plt.subplots(figsize=(6.8,4.2))
base=hy[hy.speed_m_s==base_speed]
piv=base.pivot_table(index='distance_km',columns='time_s',values='discharge_m3_s',aggfunc='mean')
sel=piv.loc[:,(piv.columns>=0)&(piv.columns<=700)]/1e6
levels=np.linspace(0,float(np.nanmax(sel.values)),6)
cmap=plt.get_cmap('viridis',5); norm=BoundaryNorm(levels,cmap.N)
im=ax.pcolormesh(sel.columns.values,sel.index.values,sel.values,shading='nearest',cmap=cmap,norm=norm,rasterized=False)
ax.set(xlabel='汇入口后时间（s）',ylabel='沿程距离（km）',title='流量过程沿程传播图（基准情景）')
legend=[Patch(facecolor=cmap(i),label=f'{levels[i]:.2f}–{levels[i+1]:.2f}') for i in range(5)]
ax.legend(handles=legend,title='流量（$10^6$ m³/s）',loc='upper right',frameon=False,fontsize=6,ncol=1)
finish(fig,'process_q4_space_time')

fig, ax = plt.subplots(figsize=(6.8,4.2))
for x in [0,3.55,7.1,10.65,14.2]:
    d=base[np.isclose(base.distance_km,x)]
    if d.empty: d=base.iloc[(base.distance_km-x).abs().argsort()[:1]]
    d=d.sort_values('time_s'); cum=np.concatenate([[0],np.cumsum((d.discharge_m3_s.values[1:]+d.discharge_m3_s.values[:-1])*0.5*np.diff(d.time_s.values))])
    ax.plot(d.time_s.values,cum/1e6,label=f'{x:g} km')
ax.set(xlim=(0,900),ylim=(0,38),xlabel='汇入口后时间（s）',ylabel='累计通过体积（Mm³）',title='各断面累计体积趋于一致')
ax.legend(ncol=3,frameon=False); ax.spines[['top','right']].set_visible(False)
finish(fig,'process_q4_cumulative_volume')

# 结果图
fig, ax = plt.subplots(figsize=(6.8,4.2))
for u,color in [(40,'#D55E00'),(base_speed,'#0072B2'),(50,'#009E73')]:
    d=hy[(hy.distance_km==14.2)&(hy.speed_m_s==u)].sort_values('time_s')
    ax.plot(d.time_s,d.discharge_m3_s/1e5,color=color,label=f'平均速度：{u:.2f} m/s')
ax.axhline(2.46,color='black',ls='--',lw=1,label='同事件口岸峰值基准')
ax.set(xlim=(0,800),xlabel='汇入口后时间（s）',ylabel='口岸流量（$10^5$ m³/s）',title='速度情景主要改变峰值时刻')
ax.legend(frameon=False); ax.spines[['top','right']].set_visible(False)
finish(fig,'result_q4_port_hydrograph')

fig, ax = plt.subplots(figsize=(6.8,4.2))
base_cases=sc[(sc.speed_m_s==base_speed)]
for dur,marker,color in [(base_dur/2,'o','#D55E00'),(base_dur,'s','#0072B2'),(base_dur*2,'^','#009E73')]:
    d=base_cases[np.isclose(base_cases.duration_s,dur)]
    ax.plot(d.volume_m3/1e6,d.port_peak_m3_s/1e5,marker=marker,color=color,label=f'源项历时：{dur:.1f} s')
ax.set(xlabel='活动体积情景（Mm³）',ylabel='口岸峰值流量（$10^5$ m³/s）',title='体积增加抬升峰值；历时延长削弱峰值')
ax.legend(frameon=False); ax.spines[['top','right']].set_visible(False)
finish(fig,'result_q4_volume_duration_sensitivity')

fig, ax = plt.subplots(figsize=(6.8,4.2))
mat=base_cases.pivot_table(index='volume_m3',columns='duration_s',values='port_peak_m3_s')/1e5
im=ax.pcolormesh(np.arange(len(mat.columns)),np.arange(len(mat.index)),mat.values,shading='nearest',cmap='viridis',rasterized=False)
ax.set_xticks(range(len(mat.columns)),[f'{x:.1f}' for x in mat.columns]); ax.set_yticks(range(len(mat.index)),[f'{x/1e6:.0f}' for x in mat.index])
ax.set(xlabel='源项历时（s）',ylabel='活动体积（Mm³）',title='口岸峰值对源项条件的情景响应')
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]): ax.text(j,i,f'{mat.values[i,j]:.2f}',ha='center',va='center',color='white',fontsize=8)
finish(fig,'result_q4_peak_sensitivity')

# 输出供论文和审计使用的参数来源表。
param_rows=[
 {'parameter':'V0','value':36e6,'unit':'m3','status':'same-event literature reconstruction','source':'Li et al. 2026 DOI 10.1007/s11629-026-1482-y'},
 {'parameter':'L','value':14200,'unit':'m','status':'same-event literature reach length','source':'Li et al. 2026 DOI 10.1007/s11629-026-1482-y'},
 {'parameter':'T_adv_ref','value':350,'unit':'s','status':'same-event literature travel-time reference','source':'Li et al. 2026 DOI 10.1007/s11629-026-1482-y'},
 {'parameter':'Q_port_target','value':246000,'unit':'m3/s','status':'same-event calibration target','source':'Li et al. 2026 DOI 10.1007/s11629-026-1482-y'},
 {'parameter':'r_peak','value':0.11,'unit':'1','status':'same-event peak ratio calibration target','source':'Li et al. 2026 DOI 10.1007/s11629-026-1482-y'},
 {'parameter':'sigma_L','value':summary['calibrated_sigma_l_s'],'unit':'s','status':'numerically calibrated from same-event peak ratio','source':'q4_routing.py'}]
with (RES/'q4_event_parameters.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=param_rows[0].keys());w.writeheader();w.writerows(param_rows)
print(json.dumps({'figures':len(list(OUT.glob('*q4*.png'))),'scenario_count':len(sc),'max_balance_error':float(bal.relative_error.max())},ensure_ascii=False,indent=2))
