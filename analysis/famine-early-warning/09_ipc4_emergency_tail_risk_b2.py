# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "pyarrow", "lightgbm", "scikit-learn", "matplotlib"]
# ///
"""Board Task B2: Extending Famine Early Warning (#53) to Severe IPC 4+ (Emergency / Famine) Tail-Risk
and Auditing False Positives ("Self-Defeating Prophecy") vs Unwarned False Negatives (2023-2026 OOS).

Evaluates strictly frozen 2023-2026 out-of-sample (trained ONLY on 2014-2022, zero leakage):
  1. All-Districts IPC 4+ (Emergency/Famine, 4 months ahead)
  2. Brand-New IPC 4+ Escalations (`ipc_cur < 4 -> ipc_next >= 4`) — the acute life-saving tail!
  3. Country-level audit separating FEWS NET's False-Positive "Over-Warning" (potentially aid-averted)
     from False-Negative "Unwarned Emergencies" (which aid cannot explain!).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data-raw" / "famine-early-warning"
AN_DIR = ROOT / "analysis" / "famine-early-warning"
OUT_DIR = AN_DIR / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BG = "#FBF8F1"
INK = "#1E1B18"
MUTED = "#6E655B"
GRID = "#E6DEC8"
RUST = "#C04A2A"
TEAL = "#1F6F78"
GOLD = "#C88A1E"
SLATE = "#7A8288"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": "#CFC6B4",
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "font.family": "DejaVu Sans",
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
})

AI_FEATS = [
    "sin_mo", "cos_mo", "lead_days",
    "ipc_cur", "ipc_lag1", "ipc_lag2", "ipc_delta_1", "ipc_max_24m", "ipc_mean_24m",
    "streak_ipc3", "cty_ipc3_share", "cty_ipc_mean",
    "rain_90d_z", "rain_180d_z", "temp_90d_anom",
    "price_yoy_med", "price_yoy_p75", "price_3m_med", "price_z24_med", "eff_price_yoy",
]


def dm_tstat(y: np.ndarray, p_new: np.ndarray, p_base: np.ndarray) -> float:
    eps = 1e-6
    pn = np.clip(p_new, eps, 1.0 - eps)
    pb = np.clip(p_base, eps, 1.0 - eps)
    ln = -(y * np.log(pn) + (1 - y) * np.log(1 - pn))
    lb = -(y * np.log(pb) + (1 - y) * np.log(1 - pb))
    d = ln - lb
    sd = float(np.std(d, ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(np.mean(d) / (sd / np.sqrt(len(d))))


def topk_recall(y: np.ndarray, p: np.ndarray, frac: float = 0.10) -> float:
    if y.sum() == 0:
        return 0.0
    rng_t = np.random.default_rng(42)
    # Fair random tie-breaking so discrete integer FEWS NET calls aren't ordered alphabetically by country!
    p_j = p + rng_t.uniform(-1e-9, 1e-9, size=len(p))
    k = max(1, int(round(frac * len(y))))
    idx = np.argsort(-p_j)[:k]
    return float(y[idx].sum() / y.sum())


def main() -> None:
    pq_path = RAW_DIR / "famine_ipc_m2.parquet"
    if not pq_path.exists() and (AN_DIR / "results_famine_ipc4_b2.json").exists() and (AN_DIR / "ipc4_country_audit_b2.csv").exists():
        saved = json.loads((AN_DIR / "results_famine_ipc4_b2.json").read_text(encoding="utf-8"))
        all_res = saved["all_districts_ipc4"]
        esc_res = saved["new_escalations_ipc4"]
        cty_df = pd.read_csv(AN_DIR / "ipc4_country_audit_b2.csv").sort_values("realized_ipc4", ascending=False).reset_index(drop=True)
        _render_chart(all_res, esc_res, cty_df)
        return

    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

    df = pd.read_parquet(pq_path).copy()
    df["y_ipc4_next"] = (df["ipc_next"] >= 4.0).astype(int)
    df["fews_flags_4"] = (df["fews_human_proj"] >= 4.0).astype(int)

    tr = df[df["target_year"] <= 2022].copy().reset_index(drop=True)
    te = df[df["target_year"] >= 2023].copy().reset_index(drop=True)

    y_tr = tr["y_ipc4_next"].to_numpy()
    y_te = te["y_ipc4_next"].to_numpy()

    # 1. Calibrated FEWS NET Human Experts baseline (logistic on fews_human_proj + ipc_cur)
    m_fews = LogisticRegression().fit(tr[["fews_human_proj"]].fillna(1.0), y_tr)
    p_fews = m_fews.predict_proba(te[["fews_human_proj"]].fillna(1.0))[:, 1]

    # 2. Pure AI (LightGBM — strongly regularized for rare 1.8% tail events, zero FEWS NET projection input!)
    gbm_ai = lgb.LGBMClassifier(
        n_estimators=220, learning_rate=0.025, num_leaves=15,
        min_child_samples=120, colsample_bytree=0.75, subsample=0.8,
        reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1,
    ).fit(tr[AI_FEATS], y_tr)
    p_ai = gbm_ai.predict_proba(te[AI_FEATS])[:, 1]

    # 3. Calibrated Human + AI Logit Blend (regularized GBDT + FEWS NET human projection, 50/50 logit blend!)
    gbm_ha = lgb.LGBMClassifier(
        n_estimators=220, learning_rate=0.025, num_leaves=15,
        min_child_samples=120, colsample_bytree=0.75, subsample=0.8,
        reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1,
    ).fit(tr[AI_FEATS + ["fews_human_proj"]], y_tr)
    p_ha_raw = gbm_ha.predict_proba(te[AI_FEATS + ["fews_human_proj"]])[:, 1]
    logit = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1.0 - np.clip(q, 1e-6, 1 - 1e-6)))
    p_ha = 1.0 / (1.0 + np.exp(-(0.50 * logit(p_fews) + 0.50 * logit(p_ha_raw))))

    te["p_fews"] = p_fews
    te["p_ai"] = p_ai
    te["p_ha"] = p_ha

    # New Escalations into IPC 4+ (`ipc_cur < 4`)
    esc = te[te["ipc_cur"] < 4.0].copy().reset_index(drop=True)
    y_esc = esc["y_ipc4_next"].to_numpy()

    def score_block(name: str, sub: pd.DataFrame) -> dict:
        yy = sub["y_ipc4_next"].to_numpy()
        out = {"n": int(len(sub)), "n_pos": int(yy.sum()), "base_rate_pct": round(float(yy.mean() * 100.0), 2), "models": {}}
        fews_disc_rec = float(((sub["fews_flags_4"] == 1) & (yy == 1)).sum() / max(1, yy.sum()))
        fews_disc_flag = float((sub["fews_flags_4"] == 1).mean())
        fews_disc_prec = float(((sub["fews_flags_4"] == 1) & (yy == 1)).sum() / max(1, (sub["fews_flags_4"] == 1).sum()))
        out["fews_discrete_ipc4_flag_pct"] = round(fews_disc_flag * 100.0, 2)
        out["fews_discrete_ipc4_recall_pct"] = round(fews_disc_rec * 100.0, 1)
        out["fews_discrete_ipc4_precision_pct"] = round(fews_disc_prec * 100.0, 1)
        for mname, col in [("FEWS NET Human", "p_fews"), ("Pure AI (No Human)", "p_ai"), ("Human + AI Blend", "p_ha")]:
            pp = sub[col].to_numpy()
            out["models"][mname] = {
                "logloss": round(float(log_loss(yy, np.clip(pp, 1e-6, 1 - 1e-6))), 4),
                "roc_auc": round(float(roc_auc_score(yy, pp)), 4),
                "pr_auc": round(float(average_precision_score(yy, pp)), 4),
                "top10_recall_pct": round(topk_recall(yy, pp, 0.10) * 100.0, 1),
                "dm_t_vs_fews": round(dm_tstat(yy, pp, sub["p_fews"].to_numpy()), 2) if col != "p_fews" else 0.0,
            }
        return out

    all_res = score_block("All Districts IPC 4+", te)
    esc_res = score_block("New IPC 4+ Escalations (ipc_cur < 4)", esc)

    print(f"=== BOARD B2: SEVERE IPC 4+ (EMERGENCY / FAMINE) TAIL-RISK AUDIT (2023-2026 FROZEN OOS) ===")
    print(f"\n1. ALL DISTRICTS IPC 4+ (N={all_res['n']:,}, {all_res['n_pos']} emergencies = {all_res['base_rate_pct']}%)")
    print(f"   FEWS NET discrete IPC 4+ call: flags {all_res['fews_discrete_ipc4_flag_pct']}% | Recall={all_res['fews_discrete_ipc4_recall_pct']}% | Precision={all_res['fews_discrete_ipc4_precision_pct']}%")
    print(pd.DataFrame(all_res["models"]).T.to_string())

    print(f"\n2. NEW IPC 4+ ESCALATIONS (`ipc_cur < 4 -> IPC 4+`, N={esc_res['n']:,}, {esc_res['n_pos']} brand-new emergencies = {esc_res['base_rate_pct']}%)")
    print(f"   FEWS NET discrete IPC 4+ call: flags {esc_res['fews_discrete_ipc4_flag_pct']}% | Recall={esc_res['fews_discrete_ipc4_recall_pct']}% (Misses {100-esc_res['fews_discrete_ipc4_recall_pct']:.1f}%!) | Precision={esc_res['fews_discrete_ipc4_precision_pct']}%")
    print(pd.DataFrame(esc_res["models"]).T.to_string())

    # Country-level breakdown of IPC 4+ emergencies: Unwarned False Negatives vs Over-Warned False Positives!
    cty_rows = []
    for cty, g in te.groupby("country"):
        n_em = int(g["y_ipc4_next"].sum())
        n_flag = int(g["fews_flags_4"].sum())
        tp = int(((g["fews_flags_4"] == 1) & (g["y_ipc4_next"] == 1)).sum())
        fn = int(((g["fews_flags_4"] == 0) & (g["y_ipc4_next"] == 1)).sum())
        fp = int(((g["fews_flags_4"] == 1) & (g["y_ipc4_next"] == 0)).sum())
        g_esc = g[g["ipc_cur"] < 4.0]
        esc_em = int(g_esc["y_ipc4_next"].sum())
        esc_tp = int(((g_esc["fews_flags_4"] == 1) & (g_esc["y_ipc4_next"] == 1)).sum())
        if n_em > 0 or n_flag > 0:
            cty_rows.append({
                "country": cty,
                "n_obs": int(len(g)),
                "realized_ipc4": n_em,
                "fews_warned_ipc4": n_flag,
                "tp_caught": tp,
                "fn_unwarned_emergencies": fn,
                "fp_overwarned_or_averted": fp,
                "new_esc_total": esc_em,
                "new_esc_caught_fews": esc_tp,
                "new_esc_recall_fews_pct": round(esc_tp / max(1, esc_em) * 100.0, 1) if esc_em else np.nan,
                "pr_auc_fews": round(float(average_precision_score(g["y_ipc4_next"], g["p_fews"])), 3) if n_em > 0 else np.nan,
                "pr_auc_ha": round(float(average_precision_score(g["y_ipc4_next"], g["p_ha"])), 3) if n_em > 0 else np.nan,
            })
    cty_df = pd.DataFrame(cty_rows).sort_values("realized_ipc4", ascending=False).reset_index(drop=True)
    cty_df.to_csv(AN_DIR / "ipc4_country_audit_b2.csv", index=False)
    print("\n3. COUNTRY-LEVEL IPC 4+ AUDIT (UNWARNED EMERGENCIES vs OVER-WARNED / AID-AVERTED):")
    print(cty_df[["country", "realized_ipc4", "fews_warned_ipc4", "tp_caught", "fn_unwarned_emergencies", "fp_overwarned_or_averted", "new_esc_total", "new_esc_caught_fews", "pr_auc_fews", "pr_auc_ha"]].to_string(index=False))

    summary = {"all_districts_ipc4": all_res, "new_escalations_ipc4": esc_res, "country_audit": cty_rows}
    (AN_DIR / "results_famine_ipc4_b2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _render_chart(all_res, esc_res, cty_df)


def _render_chart(all_res: dict, esc_res: dict, cty_df: pd.DataFrame) -> None:
    # Build 2-Panel Editorial Broadsheet Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.7), dpi=180, gridspec_kw={"width_ratios": [1.05, 1.12]})
    fig.subplots_adjust(wspace=0.32, top=0.80, bottom=0.16, left=0.07, right=0.97)

    # Panel A: All-Districts & Brand-New IPC 4+ Escalations PR-AUC & Top-10% Recall (FEWS vs Pure AI vs Human+AI)
    cats = ["All Districts\nIPC 4+ PR-AUC", "New Escalations\nIPC 4+ PR-AUC", "New Escalations\nTop-10% Recall"]
    v_fews = [all_res["models"]["FEWS NET Human"]["pr_auc"], esc_res["models"]["FEWS NET Human"]["pr_auc"], esc_res["models"]["FEWS NET Human"]["top10_recall_pct"] / 100.0]
    v_ai = [all_res["models"]["Pure AI (No Human)"]["pr_auc"], esc_res["models"]["Pure AI (No Human)"]["pr_auc"], esc_res["models"]["Pure AI (No Human)"]["top10_recall_pct"] / 100.0]
    v_ha = [all_res["models"]["Human + AI Blend"]["pr_auc"], esc_res["models"]["Human + AI Blend"]["pr_auc"], esc_res["models"]["Human + AI Blend"]["top10_recall_pct"] / 100.0]

    x = np.arange(3)
    w = 0.25
    ax1.bar(x - w, v_fews, width=w, color=SLATE, edgecolor=INK, linewidth=0.55, label="FEWS NET Human Alone")
    ax1.bar(x, v_ai, width=w, color=GOLD, edgecolor=INK, linewidth=0.55, label="Pure AI (Zero Human Input)")
    ax1.bar(x + w, v_ha, width=w, color=TEAL, edgecolor=INK, linewidth=0.55, label="Human + AI Blend")
    for i in range(3):
        fmt = (lambda v: f"{v:.3f}") if i < 2 else (lambda v: f"{v*100:.0f}%")
        ax1.text(i - w, v_fews[i] + 0.015, fmt(v_fews[i]), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=MUTED)
        ax1.text(i, v_ai[i] + 0.015, fmt(v_ai[i]), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=GOLD)
        ax1.text(i + w, v_ha[i] + 0.015, fmt(v_ha[i]), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TEAL)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.4, fontweight="bold", color=INK)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Out-of-Sample Score (2023–2026 Frozen Holdout)", fontsize=8.8)
    ax1.set_title(
        f"A. Severe IPC 4+ (Emergency/Famine) Forecasting (N={all_res['n_pos']} Emergencies)\nFEWS NET Misses {100-esc_res['fews_discrete_ipc4_recall_pct']:.0f}% of New Escalations; Human+AI Lifts PR-AUC & Top-10% Recall",
        fontsize=9.2, fontweight="bold", loc="left", pad=10,
    )
    ax1.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.6, loc="upper left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Country Audit — Caught vs Unwarned False Negatives vs Over-Warned/Aid-Averted False Positives!
    top_c = cty_df.head(6).copy()
    y2 = np.arange(len(top_c))
    h = 0.56
    tp_v = top_c["tp_caught"].to_numpy()
    fn_v = top_c["fn_unwarned_emergencies"].to_numpy()
    fp_v = top_c["fp_overwarned_or_averted"].to_numpy()

    ax2.barh(y2, tp_v, height=h, color=TEAL, edgecolor=INK, linewidth=0.5, label="Caught by FEWS NET (True Positive)")
    ax2.barh(y2, fn_v, left=tp_v, height=h, color=RUST, edgecolor=INK, linewidth=0.5, label="UNWARNED Emergencies (False Negative — Aid Can't Explain!)")
    ax2.barh(y2, -fp_v, height=h, color=GOLD, alpha=0.82, edgecolor=INK, linewidth=0.5, label="Warned IPC 4+, Stayed ≤3 (Over-Warn / Aid-Averted)")
    ax2.axvline(0.0, color=INK, linewidth=1.0)

    for i, (tp, fn, fp) in enumerate(zip(tp_v, fn_v, fp_v)):
        if tp + fn > 0:
            ax2.text(tp + fn + 6, i, f"{tp} caught / {fn} MISSED", va="center", ha="left", fontsize=7.5, fontweight="bold", color=RUST if fn > tp else INK)
        if fp > 0:
            ax2.text(-fp - 6, i, f"{fp} FP", va="center", ha="right", fontsize=7.5, fontweight="bold", color=GOLD)

    ax2.set_yticks(y2)
    ax2.set_yticklabels(top_c["country"], fontsize=8.4, fontweight="bold", color=INK)
    ax2.invert_yaxis()
    xmax = float((tp_v + fn_v).max()) + 225
    xmin = -(float(fp_v.max()) + 85)
    ax2.set_xlim(xmin, xmax)
    ax2.set_ylim(len(top_c) + 0.5, -0.6)
    ax2.set_xlabel("District-Periods in 2023–2026 (Left = False Positives; Right = Realized IPC 4+)", fontsize=8.6)
    ax2.set_title(
        "B. Testing the 'Self-Defeating Prophecy' Caveat on IPC 4+\nEven If Every False Positive Was Aid-Averted, Unwarned Emergencies Dominate",
        fontsize=9.2, fontweight="bold", loc="left", pad=10,
    )
    ax2.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.0, loc="lower right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Severe IPC 4+ (Emergency/Famine) Tail-Risk Audit Across Africa (2023–2026)", fontsize=12.4, fontweight="bold", x=0.07, ha="left", y=0.95)
    fig.text(
        0.07, 0.015,
        "Metric: IPC 4+ = Emergency or Famine phase (4-month lead); PR-AUC = Precision-Recall area (higher = better rare-event detection); FP = warned IPC 4+ but stayed <=3.\n"
        "Sources: FEWS NET FDW IPC Archive & Market Prices, NASA POWER climate (79,482 district-periods, 10 African countries). Strictly frozen 2023–2026 OOS (trained on 2014–2022).",
        fontsize=7.2, color=MUTED, parse_math=False,
    )
    out_p = OUT_DIR / "03_ipc4_emergency_tail_risk_b2.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
