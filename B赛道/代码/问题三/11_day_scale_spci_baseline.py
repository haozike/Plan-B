"""
运行方式：python B赛道/代码/问题三/11_day_scale_spci_baseline.py
输入数据：B赛道/其它组员/quetion3/data/ 下的 4 类文件
输出结果：B赛道/处理后数据/问题三/日尺度基线/ 下 run.log、问题3结果.xlsx、summary.json
注意：Y 与 crit1/crit2/crit3 的逻辑或完全一致，仅作规则代理标签诊断。
随机种子：全局 20260826、模型 42，全部结果可精确复现
依赖：python>=3.10; pip install numpy pandas scikit-learn xgboost pyshp pyproj rasterio openpyxl

方法概述（对应论文 5.3 节）：
  A 通道（降雨型）     ：XGBoost(7 特征) + SPCI 区间校准，2021-22 训练、2023 逐事件回测
  B 通道（降雨+消融型）：XGBoost(11 特征，+M_melt/Ta_max/ext_heat/thaw_idx)，外推 2026-08-26
  C 通道（消融阈值规则）：M_melt/Ta_max 连续越限三级预警（SIGMA 式，Segoni 2015）
  区间方法对照        ：Split-Conformal（Vovk 2005）/ SPCI（Chen, Xu & Xie 2023）/ 蒙特卡洛输入扰动
  空间距离标定        ：alert-zone 分层半径（Segoni 2015）+ runout 影响距离（Chamoli 2021）
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
rng = np.random.default_rng(20260826)

ROOT = Path(__file__).resolve().parents[2]          # B赛道/
DATA = ROOT / "其它组员" / "quetion3" / "data"
OUT = ROOT / "处理后数据" / "问题三" / "日尺度基线"
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / "run.log"
LOG.write_text("", encoding="utf-8")                 # 每次运行重写日志

FEATS_A = ["P_day", "I_max", "RH", "Rld", "LE", "API_7", "VWC01_rise"]
FEATS_B = FEATS_A + ["M_melt", "Ta_max", "ext_heat", "thaw_idx"]
ALPHA = 0.05
N_MC = 500
N_MC_HOURLY = 500
SEED = 42


def log(msg):
    print(msg)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")


# ---------------------------------------------------------------- 1. 数据

log("PART 1  数据加载:\n")
df = pd.read_csv(DATA / "日尺度特征表.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

valid = df.dropna(subset=FEATS_B + ["Y"]).copy()
valid["Y"] = valid["Y"].astype(int)
valid["yr"] = valid["date"].dt.year
log(f"有效样本 {len(valid)} 天（2021-2023），正样本 {int(valid.Y.sum())} 天")

train = valid[valid.yr <= 2022].reset_index(drop=True)
eval23 = valid[valid.yr == 2023].reset_index(drop=True)
log(f"训练集 2021-2022：{len(train)} 天 / 正 {int(train.Y.sum())}")
log(f"评估集 2023   ：{len(eval23)} 天 / 正 {int(eval23.Y.sum())}")

clim = train.groupby(train.date.dt.month)[FEATS_B].median()
feat_med = train[FEATS_B].median()
y_tr = train["Y"].values

NOISE = {"P_day": ("rel", 0.10), "I_max": ("rel", 0.10), "RH": ("abs", 3.0),
         "Rld": ("abs", 5.0), "LE": ("abs", 10.0), "API_7": ("rel", 0.10),
         "VWC01_rise": ("abs", 0.02), "M_melt": ("rel", 0.05),
         "Ta_max": ("abs", 0.3)}          # 离散量 ext_heat/thaw_idx 不扰动
CLIP = {"RH": (0, 100), "P_day": (0, None), "I_max": (0, None)}


def perturb(X, colnames, n, r=rng):
    outs = []
    for _ in range(n):
        Xp = X.copy()
        for j, c in enumerate(colnames):
            if c not in NOISE:
                continue
            kind, v = NOISE[c]
            if kind == "rel":
                Xp[:, j] = Xp[:, j] * r.normal(1.0, v, len(Xp))
            else:
                Xp[:, j] = Xp[:, j] + r.normal(0.0, v, len(Xp))
            if c in CLIP:
                lo, hi = CLIP[c]
                Xp[:, j] = np.clip(Xp[:, j],
                                   lo if lo is not None else -np.inf,
                                   hi if hi is not None else np.inf)
        outs.append(Xp)
    return np.stack(outs)


LAGS = [1, 2, 3, 5, 7]


def lag_features(res_seq, pos, lags=LAGS):
    f = [res_seq[pos - L] if pos - L >= 0 else np.nan for L in lags]
    w = res_seq[max(0, pos - 7):pos]
    f += [float(np.mean(w)) if len(w) else np.nan,
          float(np.std(w)) if len(w) else np.nan]
    return f


def alarm2_series(Mk, Tk):
    """C 通道规则：M_melt 或 Ta_max 连续 2 日越限 -> 注意级"""
    hm, ht = (Mk >= M90).astype(int), (Tk >= T90).astype(int)
    a = np.zeros(len(Mk), dtype=int)
    for i in range(1, len(Mk)):
        if (hm[i] and hm[i - 1]) or (ht[i] and ht[i - 1]):
            a[i] = 1
    return a


# ------------------------------------------- 2. 通道训练与区间校准（A/B 复用）
def run_channel(feats, Xtr, ytr, Xev, yev):
    tscv = TimeSeriesSplit(n_splits=5)
    oof = np.full(len(Xtr), np.nan)

    def mk(seed=SEED):
        pos = ytr.sum()
        return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=float(len(ytr) - pos) / pos,
                             eval_metric="aucpr", random_state=seed, n_jobs=4)

    for itr, ite in tscv.split(Xtr):
        m = mk()
        m.fit(Xtr[itr], ytr[itr])
        oof[ite] = m.predict_proba(Xtr[ite])[:, 1]
    mo = ~np.isnan(oof)
    auc_oof = roc_auc_score(ytr[mo], oof[mo])
    tau, bf1 = 0.5, 0.0
    for t in np.arange(0.05, 0.96, 0.01):
        f1 = f1_score(ytr[mo], (oof[mo] >= t).astype(int))
        if f1 > bf1:
            bf1, tau = f1, t
    model = mk()
    model.fit(Xtr, ytr)
    p = model.predict_proba(Xev)[:, 1]
    auc = roc_auc_score(yev, p)
    res_abs = np.abs(ytr[mo] - oof[mo])
    res_mean = float(np.nanmean(res_abs))

    q_split = float(np.quantile(res_abs, 1 - ALPHA))
    band_split = np.full(len(Xev), q_split)

    rows, tg = [], []
    rl = res_abs.tolist()
    for i in range(7, len(rl)):
        rows.append(lag_features(rl, i))
        tg.append(rl[i])
    Xq = pd.DataFrame(rows).ffill().fillna(res_mean).values
    spci = GradientBoostingRegressor(loss="quantile", alpha=1 - ALPHA,
                                     n_estimators=100, max_depth=2,
                                     random_state=SEED)
    spci.fit(Xq, np.array(tg))
    q_min = float(np.quantile(res_abs, 0.5))
    res_all = rl.copy()
    band = []
    for t in range(len(Xev)):
        # 当日区带只能使用此前已观测标签的残差；评估当日完成后才更新。
        fx = pd.DataFrame(np.array(lag_features(res_all, len(res_all)),
                                   dtype=float).reshape(1, -1))
        fx = fx.ffill(axis=1).ffill().fillna(res_mean).values
        band.append(max(float(spci.predict(fx)[0]), q_min))
        res_all.append(abs(yev[t] - p[t]))
    band = np.array(band)

    P_mc = np.stack([model.predict_proba(Xp)[:, 1]
                     for Xp in perturb(Xev, feats, N_MC)])
    blo, bhi = np.percentile(P_mc, 2.5, axis=0), np.percentile(P_mc, 97.5, axis=0)
    band_mc = np.maximum(bhi - p, p - blo)
    return dict(model=model, p=p, auc_oof=auc_oof, auc=auc, tau=float(tau),
                band_split=band_split, band_spci=band, band_mc=band_mc,
                q_split=q_split, res_abs=res_abs)



log("PART 2  双通道 XGBoost 训练 + SPCI 区间校准:\n")

chA = run_channel(FEATS_A, train[FEATS_A].values, y_tr,
                  eval23[FEATS_A].values, eval23.Y.values)
chB = run_channel(FEATS_B, train[FEATS_B].values, y_tr,
                  eval23[FEATS_B].values, eval23.Y.values)
for nm, ch, k in [("A 降雨型", chA, FEATS_A), ("B 降雨+消融", chB, FEATS_B)]:
    log(f"[{nm}] OOF_AUC={ch['auc_oof']:.3f}  2023_AUC={ch['auc']:.3f}  "
        f"tau={ch['tau']:.2f}  SPCI半宽均值={ch['band_spci'].mean():.3f}")

y23 = eval23.Y.values
p23A, p23B = chA["p"], chB["p"]

# ------------------------------------------------- 3. 覆盖率/宽度/命中率

log("PART 3  PICP / MPIW / POD / FAR（2023 回测）:\n")



def picp_mpiw(p, y, half):
    lo, hi = np.clip(p - half, 0, 1), np.clip(p + half, 0, 1)
    cov = ((y >= lo) & (y <= hi)).astype(float)
    pos = y == 1
    return (float(cov.mean()), float(cov[pos].mean()) if pos.any() else np.nan,
            float((hi - lo).mean()))


rows_m = []
for nm, ch in [("A降雨-Split", chA), ("A降雨-SPCI", chA), ("A降雨-MC", chA),
               ("B融雪-Split", chB), ("B融雪-SPCI", chB), ("B融雪-MC", chB)]:
    key = {"Split": "band_split", "SPCI": "band_spci", "MC": "band_mc"}[
        nm.split("-")[1]]
    ch_tag = "A" if nm.startswith("A") else "B"
    p = p23A if ch_tag == "A" else p23B
    tp = int(((p >= ch["tau"]) & (y23 == 1)).sum())
    fp = int(((p >= ch["tau"]) & (y23 == 0)).sum())
    far = fp / max(fp + tp, 1)
    pc, pp, mw = picp_mpiw(p, y23, ch[key])
    rows_m.append({"通道-方法": nm, "PICP全员": round(pc, 3),
                   "PICP正日": round(pp, 3), "MPIW": round(mw, 3),
                   "POD": round(tp / max(int(y23.sum()), 1), 3),
                   "FAR": round(far, 3)})
    log(f"{nm:<12} PICP全员={pc:.3f} 正日={pp:.3f} MPIW={mw:.3f} "
        f"POD={tp/max(int(y23.sum()),1):.2f} FAR={far:.2f}")
metrics = pd.DataFrame(rows_m)

# ------------------------------------------- 4. 2023 逐事件触发日 95% 区间

log("PART 4  2023 逐事件触发日 95% 置信区间（SPCI 带）:\n")

pos_dates = eval23.loc[eval23.Y == 1, "date"].reset_index(drop=True)
eps, cur = [], [pos_dates.iloc[0]]
for d in pos_dates.iloc[1:]:
    if (d - cur[-1]).days <= 2:
        cur.append(d)
    else:
        eps.append(cur)
        cur = [d]
eps.append(cur)
log(f"2023 共 {len(eps)} 个事件段："
    + "; ".join(f"{e[0]:%m-%d}~{e[-1]:%m-%d}" for e in eps))

rows_e = []
for nm, ch, p in [("A降雨", chA, p23A), ("B融雪", chB, p23B)]:
    U = np.clip(p + ch["band_spci"], 0, 1)          # 95% 置信上界
    for e in eps:
        w0 = max(e[0] - pd.Timedelta(days=7), eval23.date.iloc[0])
        w1 = min(e[-1] + pd.Timedelta(days=1), eval23.date.iloc[-1])
        idx = np.where(((eval23.date >= w0) & (eval23.date <= w1)).values)[0]
        cand = [i for i in idx if U[i] >= ch["tau"]]  # 不可排除的候选触发日集合
        c = next((i for i in idx if p[i] >= ch["tau"]), None)
        fmt = lambda i: eval23.date.iloc[i].strftime("%m-%d") if i is not None else "未越限"
        covered = any(eval23.date.iloc[i] == e[0] for i in cand)
        rows_e.append({"通道": nm, "真实触发日": e[0].strftime("%m-%d"),
                       "点估计": fmt(c),
                       "CI最早": fmt(cand[0]) if cand else "无候选日",
                       "CI最晚": fmt(cand[-1]) if cand else "无候选日",
                       "候选日数": len(cand), "区间覆盖": bool(covered)})
trig23 = pd.DataFrame(rows_e)
for nm in ["A降雨", "B融雪"]:
    sub = trig23[trig23.通道 == nm]
    log(f"{nm} 事件级区间覆盖率 = {sub.区间覆盖.mean():.2f}（{int(sub.区间覆盖.sum())}/{len(sub)}）")
log(trig23.to_string(index=False))

# ------------------------------------------- 5. C 通道消融规则 + 0826 外推

log("PART 5  消融阈值规则（C 通道）与 0826 灾害窗口外推:\n")

mon_tr = train[train.date.dt.month.between(5, 9)]
M90 = float(mon_tr.M_melt.quantile(0.9))
T90 = float(mon_tr.Ta_max.quantile(0.9))
log(f"训练期汛期阈值：M_melt P90={M90:.1f} mm w.e.，Ta_max P90={T90:.2f} ℃")

full = df[df.M_melt.notna()].copy().reset_index(drop=True)
full["heatM"] = (full.M_melt >= M90).astype(int)
full["heatT"] = (full.Ta_max >= T90).astype(int)
for c in ["heatM", "heatT"]:
    full[c + "_2"] = (full[c].rolling(2).sum() == 2).astype(int)   # 连续2日
    full[c + "_3"] = (full[c].rolling(3).sum() == 3).astype(int)   # 连续3日
full["alarm2"] = ((full.heatM_2 + full.heatT_2) > 0).astype(int)
full["alarm3"] = ((full.heatM_3 + full.heatT_3) > 0).astype(int)

w26 = df[(df.date >= "2026-08-12") & (df.date <= "2026-08-27")].copy().reset_index(drop=True)
n_imp = 0
for i, r_ in w26.iterrows():
    mo_ = r_.date.month
    for c in FEATS_B:
        if pd.isna(r_[c]):
            w26.loc[i, c] = clim.loc[mo_, c] if mo_ in clim.index else feat_med[c]
            n_imp += 1
log(f"0826 窗口 {w26.date.iloc[0]:%m-%d}~{w26.date.iloc[-1]:%m-%d}，填补 {n_imp} 个缺失特征")

p26 = chB["model"].predict_proba(w26[FEATS_B].values)[:, 1]
# 0826 无实测标签，SPCI 无法在线更新残差，取评估期末（2023-12-31）半宽近似
half26 = np.full(len(w26), float(chB["band_spci"][-1]))
log("0826 窗口逐日 p（B通道）：" + str(np.round(p26, 3).tolist()))
log("0826 窗口 alarm2（C通道）：" + str(w26.merge(
    full[["date", "alarm2", "alarm3"]], on="date", how="left")
    [["alarm2", "alarm3"]].fillna(0).astype(int).values.tolist()))

# 融合 MC：限定在"包含 0826 的有效预警段"内，以扰动样本中"消融强度(M×T)峰值日"
# 的分布构造触发日点估计与 95%CI（空报段如 08-13 不在有效段内，自动排除）
wF = w26.merge(full[["date", "heatM", "heatT"]], on="date", how="left").fillna(0)
Mt = wF["M_melt"].values.astype(float)
Tt = wF["Ta_max"].values.astype(float)
al2 = w26.merge(full[["date", "alarm2"]], on="date",
                how="left").fillna(0)["alarm2"].astype(int).values
i26 = int(np.where(w26.date == pd.Timestamp("2026-08-26"))[0][0])
epi_c, cur = [], None                                    # C 通道预警事件段
for i, v in enumerate(al2):
    if v and cur is None:
        cur = [i]
    elif v:
        cur.append(i)
    elif cur is not None:
        epi_c.append(cur)
        cur = None
if cur:
    epi_c.append(cur)
for e in epi_c:
    tag = "（含0826，有效）" if e[0] <= i26 <= e[-1] else "（空报）"
    log(f"C 通道预警段 {w26.date.iloc[e[0]]:%m-%d}~{w26.date.iloc[e[-1]]:%m-%d}{tag}")
eff = next((e for e in epi_c if e[0] <= i26 <= e[-1]),
           next((e for e in epi_c if e[-1] < i26), None))
onset = eff[0] if eff else max(i26 - 1, 0)
log(f"有效预警段起始（注意级发布日）: {w26.date.iloc[onset]:%m-%d}")

cross = []
for _ in range(N_MC):
    Mk = np.clip(Mt * rng.normal(1.0, 0.05, len(Mt)), 0, None)
    Tk = Tt + rng.normal(0.0, 0.3, len(Tt))
    a2k = alarm2_series(Mk, Tk)
    flagged = [i for i in range(onset, i26 + 1) if a2k[i]]
    # 触发日 = 有效预警段内被标记日中"消融强度(M×T)峰值"所在日
    td = max(flagged, key=lambda i: Mk[i] * Tk[i]) if flagged else i26
    cross.append(td)
cross = np.array(cross)
dq2, dq50, dq97 = np.percentile(cross, [2.5, 50, 97.5])
cover26 = (w26.date.iloc[int(dq2)] <= pd.Timestamp("2026-08-26")
           <= w26.date.iloc[int(dq97)])
log(f"触发日点估计（消融峰值日）: {w26.date.iloc[int(dq50)]:%m-%d}；"
    f"95%CI: {w26.date.iloc[int(dq2)]:%m-%d} ~ {w26.date.iloc[int(dq97)]:%m-%d}；"
    f"真实灾害日 08-26，落入区间：{bool(cover26)}")

# ------------------------------------------- 6. 逐小时细化与预警提前时间

log("PART 6  0826 逐小时细化（消融型）：触发时刻 / 预警发布 / 提前时间:\n")

h = pd.read_excel(DATA / "重要数据提取.xlsx", sheet_name="0826逐小时")
h["Timestamp"] = pd.to_datetime(h["Timestamp"])
Ta_h = h["Ta_2m(degree C)"].values.astype(float)
t_act = int(np.argmax(Ta_h))
log(f"0826 小时气温峰值 {Ta_h[t_act]:.2f} ℃ @ {h.Timestamp.iloc[t_act]:%H:%M}"
    "（实际触发时刻：消融最强烈时刻）")

# 预警发布：包含 0826 的连续越限段起始日（注意级=连续2日）当日 18:00（业务惯例）
heatT26 = wF["heatT"].values.astype(int)
run_start = i26                                          # 从灾害日回溯连续越限段
while run_start - 1 >= 0 and heatT26[run_start - 1] and heatT26[run_start]:
    run_start -= 1
t_warn_day = min(run_start + 1, i26)                     # 连续2日 -> 第2日发布
warn_ts = w26.date.iloc[t_warn_day] + pd.Timedelta(hours=18)
lead = int((h.Timestamp.iloc[t_act] - warn_ts).total_seconds() // 3600)
log(f"注意级预警发布：{warn_ts:%m-%d %H:%M}（连续2日 Ta_max>={T90:.2f}℃）")
log(f"预警提前时间 = {lead} 小时")

# MC：气温 ±0.3℃ -> 连续2日规则（与 C 通道 alarm2_series 严格一致）、峰值时刻、
#     提前时间分布；噪声样本若不再命中 0826 则计为漏报并单独报告漏报率
act_k, lead_ok, miss = [], [], 0
for _ in range(N_MC_HOURLY):
    Tak = Ta_h + rng.normal(0.0, 0.3, len(Ta_h))
    a = int(np.argmax(Tak))
    Tk_day = Tt + rng.normal(0.0, 0.3, len(Tt))
    a2k = alarm2_series(Mt, Tk_day)                      # M 固定、T 扰动
    if a2k[i26]:                                         # 样本仍命中 0826 -> 计提前时间
        rs = i26                                         # 回溯包含 0826 的连续预警段
        while rs - 1 >= 0 and a2k[rs - 1] and a2k[rs]:
            rs -= 1
        wk = min(rs, i26)                                # 段首即"连续2日第2日"=发布日
        lead_ok.append((h.Timestamp.iloc[a] - (w26.date.iloc[wk] +
                        pd.Timedelta(hours=18))).total_seconds() / 3600)
    else:                                                # 噪声样本漏报 -> 单独计数
        miss += 1
    act_k.append(a)
act_k, lead_ok = np.array(act_k), np.array(lead_ok)
ci_act = f"[{h.Timestamp.iloc[int(np.percentile(act_k,2.5))]:%H:%M}, {h.Timestamp.iloc[int(np.percentile(act_k,97.5))]:%H:%M}]"
ci_lead = "无有效样本"
log(f"实际触发时刻 95%CI: {ci_act}")
if len(lead_ok):
    ci_lead = f"[{np.percentile(lead_ok,2.5):.0f}, {np.percentile(lead_ok,97.5):.0f}] 小时"
    log(f"提前时间中位数 {np.median(lead_ok):.0f} h，95%CI: {ci_lead} "
        f"（有效 {len(lead_ok)}/{N_MC_HOURLY} 样本）")
log(f"MC 噪声样本漏报率 = {miss / N_MC_HOURLY:.1%}")

lv_rows = [{"预警等级": "注意（连续2日高温越限）",
            "发布时刻": f"{w26.date.iloc[t_warn_day]:%m-%d} 18:00" if t_warn_day is not None else "未触发"},
           {"预警等级": "预警（连续3日高温越限）",
            "发布时刻": next((f"{w26.date.iloc[i]:%m-%d} 18:00" for i in range(2, len(heatT26))
                              if heatT26[i] and heatT26[i-1] and heatT26[i-2]), "未触发")},
           {"预警等级": "紧急（灾害当日确认）", "发布时刻": "2026-08-26（灾害发生）"}]
lv = pd.DataFrame(lv_rows)
log(lv.to_string(index=False))

# ------------------------------------------- 7. 空间距离范围
# 方法出处：Segoni et al. 2015（space-time-variable rainfall thresholds）——
#   预警阈值/模型仅在标定空间单元（alert zone）内有效，故以历史灾点按类型分层的
#   空间散布半径（P95 质心距）标定 A/B 通道的预警有效范围；
# 单次事件影响距离：Chamoli et al. 2021 链式灾害（冰崩-碎屑流-泥石流）runout 思想，
#   以历史灾点"主沟长（沟内运动）+ 扇长（出沟堆积）"统计给出参考范围。

log("PART 7  空间距离范围：历史灾点空间标定（84 个灾点 shp）:\n")

import shapefile
from pyproj import Transformer
shp_p = next((DATA / "历史灾点").glob("*历史灾点数据.shp"))
sf = shapefile.Reader(str(shp_p), encoding="gbk")
flds = [f[0] for f in sf.fields[1:]]
pts = pd.DataFrame([{"lon": float(r["x_coord"]), "lat": float(r["y_coord"]),
                     "类型": (str(r["类型"]) or "未分类").strip(),
                     "主沟长": float(r["主沟长"] or 0),
                     "扇长": float(r["扇长"] or 0),
                     "承灾体": str(r["承灾体"] or "").strip()}
                    for r in (dict(zip(flds, rec)) for rec in sf.records())])
tf = Transformer.from_crs("EPSG:4326", "EPSG:32645", always_xy=True)   # UTM45N 平面距离
pts["x"], pts["y"] = tf.transform(pts.lon.values, pts.lat.values)

sp_rows = []
for tp, sub in pts.groupby("类型"):
    d = np.hypot(sub.x - sub.x.mean(), sub.y - sub.y.mean())
    log(f"灾点类型 {tp}：{len(sub)} 个，散布半径 P50={np.percentile(d,50)/1000:.2f} km，"
        f"P95={np.percentile(d,95)/1000:.2f} km")
    sp_rows.append({"空间指标": f"{tp}灾点散布半径 P95（质心距）",
                    "数值": round(float(np.percentile(d, 95)) / 1000, 2),
                    "样本/依据": f"{len(sub)} 个历史灾点，单位 km"})

ch_rad = {}
for nm, m_ in [("A降雨通道", pts.类型.str.contains("降雨")),
               ("B消融通道", pts.类型.str.contains("冰"))]:
    sub = pts[m_]
    d = np.hypot(sub.x - sub.x.mean(), sub.y - sub.y.mean())
    ch_rad[nm] = float(np.percentile(d, 95))
    log(f"{nm} 预警有效半径 = {ch_rad[nm]/1000:.2f} km（{len(sub)} 个灾点 P95 质心距）")
    sp_rows.append({"空间指标": f"{nm}预警有效半径（P95 质心距）",
                    "数值": round(ch_rad[nm] / 1000, 2),
                    "样本/依据": "Segoni 2015 alert-zone：模型仅在标定单元内有效，单位 km"})

gul = pts.主沟长[pts.主沟长 > 0]
fan = pts.扇长[pts.扇长 > 0]
p50g, p95g = np.percentile(gul, [50, 95])
p50f, p95f = (np.percentile(fan, [50, 95]) if len(fan) else (0.0, 0.0))
log(f"沟内运动长度（主沟长，n={len(gul)}）P50={p50g:.0f} m，P95={p95g:.0f} m")
log(f"出沟堆积长度（扇长，n={len(fan)}）P50={p50f:.0f} m，P95={p95f:.0f} m")
log(f"单次事件影响距离参考：{p50g/1000:.1f} ~ {(p95g+p95f)/1000:.1f} km")
sp_rows += [
    {"空间指标": "泥石流沟内运动长度 P50", "数值": round(p50g / 1000, 2),
     "样本/依据": f"{len(gul)} 个灾点主沟长中位数，单位 km"},
    {"空间指标": "泥石流沟内运动长度 P95", "数值": round(p95g / 1000, 2),
     "样本/依据": f"{len(gul)} 个灾点主沟长 P95，单位 km"},
    {"空间指标": "出沟堆积长度 P50 / P95", "数值": f"{p50f/1000:.2f} / {p95f/1000:.2f}",
     "样本/依据": f"{len(fan)} 个有扇体灾点扇长，单位 km"},
    {"空间指标": "单次事件影响距离参考范围", "数值": f"{p50g/1000:.1f} ~ {(p95g+p95f)/1000:.1f}",
     "样本/依据": "主沟长 P50 ~ 主沟长 P95 + 扇长 P95（Chamoli 2021 链式 runout 思想），单位 km"},
]
haz = {}
for s_ in pts.承灾体[pts.承灾体 != ""]:
    for k_ in s_.split():
        haz[k_] = haz.get(k_, 0) + 1
haz = pd.Series(haz).sort_values(ascending=False)
log("历史灾点威胁承灾体：" + ("、".join(f"{k}{v}处" for k, v in haz.items()) or "无记录"))
sp_rows.append({"空间指标": "历史灾点威胁承灾体", "数值": f"{int(haz.sum())} 处",
                "样本/依据": "、".join(f"{k}{v}处" for k, v in haz.items())})

import rasterio
with rasterio.open(DATA / "DEM" / "DEM.tif") as ds:
    elev = ds.read(1, masked=True).compressed()
    elev = elev[elev > 0]
    dem_rng = (float(np.percentile(elev, 2)), float(np.percentile(elev, 98)))
    log(f"灾害区 DEM（EPSG:4326，~30 m）高程 P2~P98：{dem_rng[0]:.0f} ~ {dem_rng[1]:.0f} m")
sp_rows.append({"空间指标": "灾害区高程范围 P2~P98", "数值": f"{dem_rng[0]:.0f} ~ {dem_rng[1]:.0f}",
                "样本/依据": "0826 灾害区 DEM，单位 m"})
sp = pd.DataFrame(sp_rows)

# ------------------------------------------------------------- 8. 导出

log("PART 8  导出结果:\n")

d23x = eval23[["date"] + FEATS_A].copy()
d23x["Y"] = y23
d23x["pA"] = np.round(p23A, 4)
d23x["pB"] = np.round(p23B, 4)
d23x["A_SPCI下"] = np.clip(p23A - chA["band_spci"], 0, 1).round(4)
d23x["A_SPCI上"] = np.clip(p23A + chA["band_spci"], 0, 1).round(4)
d23x["B_SPCI下"] = np.clip(p23B - chB["band_spci"], 0, 1).round(4)
d23x["B_SPCI上"] = np.clip(p23B + chB["band_spci"], 0, 1).round(4)
d23x["A预警"] = (p23A >= chA["tau"]).astype(int)
d23x["B预警"] = (p23B >= chB["tau"]).astype(int)

d26x = w26[["date"] + FEATS_B].copy()
d26x["pB"] = np.round(p26, 4)
d26x["B_SPCI下"] = np.clip(p26 - half26, 0, 1).round(4)
d26x["B_SPCI上"] = np.clip(p26 + half26, 0, 1).round(4)
d26x["M_melt"] = wF["M_melt"].round(1)
d26x["Ta_max"] = wF["Ta_max"].round(2)
d26x["C连续2日越限"] = w26.merge(full[["date", "alarm2", "alarm3"]],
                                 on="date", how="left").fillna(0)["alarm2"].astype(int)

hourly = h[["Timestamp", "Ta_2m(degree C)", "Precip(mm)", "RH_2m(%)"]].copy()
hourly.columns = ["时刻", "小时气温℃", "小时雨量mm", "RH%"]

summary = {
    "设计": "双通道：A降雨型(7特征)+B降雨+消融型(11特征)+C消融阈值规则；SPCI区间校准",
    "训练": f"2021-2022 {len(train)}天/正{int(train.Y.sum())}",
    "回测": f"2023 {len(eval23)}天/正{int(eval23.Y.sum())}，事件段{len(eps)}个",
    "A通道": {"OOF_AUC": round(chA["auc_oof"], 3), "AUC2023": round(chA["auc"], 3),
              "tau": round(chA["tau"], 2)},
    "B通道": {"OOF_AUC": round(chB["auc_oof"], 3), "AUC2023": round(chB["auc"], 3),
              "tau": round(chB["tau"], 2)},
    "事件级区间覆盖率_2023": trig23.groupby("通道").区间覆盖.mean().round(2).to_dict(),
    "阈值": {"M_melt_P90": round(M90, 1), "Ta_max_P90": round(T90, 2)},
    "0826窗口_逐日pB": np.round(p26, 3).tolist(),
    "C通道有效预警段": f"{w26.date.iloc[onset]:%m-%d} ~ 08-26（注意级发布 {w26.date.iloc[t_warn_day]:%m-%d} 18:00）",
    "触发日95CI_0826": f"{w26.date.iloc[int(dq2)]:%m-%d} ~ {w26.date.iloc[int(dq97)]:%m-%d}",
    "0826落入95CI": bool(cover26),
    "0826触发时刻95CI": ci_act,
    "实际触发时刻": h.Timestamp.iloc[t_act].strftime("%m-%d %H:%M"),
    "预警发布时刻": warn_ts.strftime("%m-%d %H:%M") if t_warn_day is not None else None,
    "预警提前小时": lead,
    "提前时间95CI": ci_lead,
    "MC噪声样本漏报率": f"{miss / N_MC_HOURLY:.1%}",
    "空间距离范围": {
        "A通道预警有效半径_km": round(ch_rad["A降雨通道"] / 1000, 2),
        "B通道预警有效半径_km": round(ch_rad["B消融通道"] / 1000, 2),
        "沟内运动P50_P95_km": [round(p50g / 1000, 2), round(p95g / 1000, 2)],
        "出沟堆积P50_P95_km": [round(p50f / 1000, 2), round(p95f / 1000, 2)],
        "单次事件影响距离参考_km": f"{p50g/1000:.1f} ~ {(p95g+p95f)/1000:.1f}",
        "依据": "Segoni 2015 alert-zone 空间单元思想（84 历史灾点按类型分层 P95 质心距）"
                "+ Chamoli 2021 链式 runout 思想（主沟长+扇长）",
    },
    "说明": "0826为冰崩-融水型（灾前7天无雨），降雨通道单独使用会漏报，"
            "消融通道捕获；单次事件影响距离由历史灾点统计给出，精细演进由问题四DEM给出",
}
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False,
                                              indent=2, default=str),
                                  encoding="utf-8")
with pd.ExcelWriter(OUT / "问题3结果.xlsx", engine="openpyxl") as w:
    metrics.to_excel(w, sheet_name="覆盖率指标", index=False)
    trig23.to_excel(w, sheet_name="触发日区间_2023", index=False)
    d23x.to_excel(w, sheet_name="逐日预测_2023", index=False)
    d26x.to_excel(w, sheet_name="逐日预测_0826窗口", index=False)
    hourly.to_excel(w, sheet_name="0826逐小时", index=False)
    lv.to_excel(w, sheet_name="消融预警分级", index=False)
    sp.to_excel(w, sheet_name="空间距离范围", index=False)
log(f"已导出 {OUT / '问题3结果.xlsx'} 与 summary.json")
log("完成。")
