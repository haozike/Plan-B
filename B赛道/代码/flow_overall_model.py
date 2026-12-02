"""Draw Q1-Q4 workflow tied to the current project model and scripts."""
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'math-modeling-skill/tools/figure/scripts'))
from export_figure import export_figure
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})


def box(ax,x,y,w,h,title,detail,fc='#f4f6f7'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06',linewidth=1.0,edgecolor='#253b53',facecolor=fc))
    ax.text(x+w/2,y+h*.68,title,ha='center',va='center',fontsize=8.3,fontweight='bold',color='#1d3348')
    ax.text(x+w/2,y+h*.28,detail,ha='center',va='center',fontsize=6.2,color='#263238',wrap=True)

def arr(ax,a,b):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,linewidth=1.0,color='#405a70'))

fig,ax=plt.subplots(figsize=(9.0,4.8)); ax.set_xlim(0,12);ax.set_ylim(0,6);ax.axis('off')
xs=[.25,2.25,4.25,6.25,8.25,10.25]; w=1.5; y=3.25; h=1.15
nodes=[('输入资料','站点 / 栅格 / 文献'),('问题一','环境证据排序'),('问题二','静态条件 + 触发'),('问题三','风险与到达时间'),('问题四','一维流量过程回放'),('综合输出','条件结论与限制')]
for x,(title,detail) in zip(xs,nodes): box(ax,x,y,w,h,title,detail,'#eaf1f5' if title.startswith('问题') else '#f4f6f7')
for x in xs[:-1]: arr(ax,(x+w,y+h/2),(x+2.0,y+h/2))
checks=[('数据质控','时空 / 缺测'),('空间评估','背景点比较'),('事件留出','蒋家沟'),('守恒回放','体积 / 峰值')]
for x,(title,detail) in zip(xs[1:5],checks):
    box(ax,x,1.35,w,.95,title,detail,'#fbfbfb'); arr(ax,(x+w/2,y),(x+w/2,2.33))
ax.text(6,5.35,'输入 → 分问建模 → 数值求解 → 证据核验 → 综合输出',ha='center',fontsize=10,color='#1d3348')
export_figure(fig,str(root/'figures'/'flow_overall_model'),formats=['svg','png'],dpi=450,size_inches=(9,4.8),grayscale_preview=True)
export_figure(fig,str(root/'论文'/'LaTeX论文'/'images'/'flow_overall_model'),formats=['svg','png'],dpi=450,size_inches=(9,4.8),grayscale_preview=False)
plt.close(fig)
fig,ax=plt.subplots(figsize=(8.5,3.5));ax.set_xlim(0,12);ax.set_ylim(0,4);ax.axis('off')
xs=[.3,2.7,5.1,7.5,9.9];w=1.7; yy=1.65;hh=1.25
nodes=[('事件约束','V0 / L / Q口岸'),('源项构造','体积守恒三角脉冲'),('河槽传播','平移 + 高斯弥散'),('情景扫描','V0 / T0 / u 共27组'),('结果输出','过程 / 峰值 / 敏感性')]
for x,(t,d) in zip(xs,nodes):box(ax,x,yy,w,hh,t,d,'#eaf1f5')
for x in xs[:-1]:arr(ax,(x+w,yy+hh/2),(x+2.4,yy+hh/2))
ax.text(6,3.55,'问题四：一维流量过程回放',ha='center',fontsize=10,color='#1d3348')
ax.text(6,.65,'同事件文献量约束下的基准回放；不含沿程侵蚀夹带与淹没范围',ha='center',fontsize=7.2,color='#4f5f6d')
export_figure(fig,str(root/'figures'/'flow_q4_model'),formats=['svg','png'],dpi=450,size_inches=(8.5,3.5),grayscale_preview=True)
export_figure(fig,str(root/'论文'/'LaTeX论文'/'images'/'flow_q4_model'),formats=['svg','png'],dpi=450,size_inches=(8.5,3.5),grayscale_preview=False)
plt.close(fig)
preview=root/'figures'/'preview'; preview.mkdir(exist_ok=True)
for gray in (root/'figures').glob('flow_*_grayscale.png'):
    gray.replace(preview/gray.name)
print('RESTORED_FIGURES')
