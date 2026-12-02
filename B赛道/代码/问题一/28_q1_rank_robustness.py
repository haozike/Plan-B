#!/usr/bin/env python
"""Sensitivity of the ten-factor evidence ranking to the ranking rule."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "处理后数据" / "问题一" / "20_候选池与逐年留一"
SOURCE = BASE / "full_candidate_pool.csv"


def main() -> None:
    frame = pd.read_csv(SOURCE).sort_values("evidence_priority").reset_index(drop=True)
    frame["pure_deviation_rank"] = frame["conservative_deviation_from_median"].rank(
        ascending=False, method="first"
    ).astype(int)
    tier_rank = frame["source_quality_tier"].rank(ascending=False, method="average")
    frame["borda_score"] = tier_rank + frame["pure_deviation_rank"]
    frame["borda_rank"] = frame["borda_score"].rank(ascending=True, method="first").astype(int)

    counts = np.zeros(len(frame), dtype=int)
    weights = np.linspace(0, 1, 101)
    for weight in weights:
        score = (weight * frame["source_quality_tier"].to_numpy() / 3 +
                 (1 - weight) * 2 * frame["conservative_deviation_from_median"].to_numpy())
        order = np.lexsort((frame["factor"].to_numpy(),
                            -frame["conservative_deviation_from_median"].to_numpy(), -score))
        counts[order[:5]] += 1
    frame["weighted_top5_frequency"] = counts / len(weights)

    main_top = set(frame.loc[frame.evidence_priority <= 5, "factor"])
    pure_top = set(frame.loc[frame.pure_deviation_rank <= 5, "factor"])
    borda_top = set(frame.loc[frame.borda_rank <= 5, "factor"])
    summary = {
        "weights": "101 equally spaced values in [0,1]",
        "score": "w*(source_quality_tier/3)+(1-w)*2*conservative_deviation_from_median",
        "ties": "deviation descending, then factor name ascending",
        "top5_same_for_all_weights": bool((counts[:5] == len(weights)).all() and (counts[5:] == 0).all()),
        "top5_same_pure_deviation": main_top == pure_top,
        "top5_same_borda": main_top == borda_top,
        "spearman_main_vs_pure_deviation": float(spearmanr(frame.evidence_priority, frame.pure_deviation_rank).statistic),
        "spearman_main_vs_borda": float(spearmanr(frame.evidence_priority, frame.borda_rank).statistic),
        "caveat": "These are ranking-rule perturbations of one case, not independent disaster-label validation.",
    }
    frame[["evidence_priority", "factor", "source_quality_tier",
           "conservative_deviation_from_median", "pure_deviation_rank",
           "borda_rank", "weighted_top5_frequency"]].to_csv(
        BASE / "rank_robustness.csv", index=False, encoding="utf-8-sig")
    (BASE / "rank_robustness.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
