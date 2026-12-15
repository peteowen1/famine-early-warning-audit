# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "pyarrow", "matplotlib"]
# ///
"""Generate clean broadsheet editorial chart for Idea #53 (Famine Early Warning & FEWS NET Human Forecast Audit)."""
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


def main() -> None:
    oos = pd.read_parquet(RAW_DIR / "preds_famine_oos_2023_2026.parquet")
    res = json.loads((AN_DIR / "results_famine_53.json").read_text(encoding="utf-8"))

    # Focus on Critical New-Crisis Onset subset (IPC_cur < 3 -> newly entering Crisis/Emergency IPC 3+ in ~4 mo)
    on = oos[oos["ipc_cur"] < 3.0].copy()
    y = on["y_ipc3_next"].to_numpy()
    aud = res["temporal_onset_fews_audit"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), dpi=180)
    fig.subplots_adjust(wspace=0.28, top=0.82, bottom=0.14, left=0.07, right=0.97)

    # Panel A: New-Crisis Onset Capture Curve (Alert Budget 2%..30% vs % of New Crises Caught 4 Months Early)
    rng = np.random.default_rng(42)
    budgets = np.linspace(0.02, 0.30, 29)
    for lbl, col, color, ls, lw in [
        ("Persistence (IPC_cur only, tie-broken)", "p_pers", SLATE, ":", 1.9),
        ("Data-Driven Hybrid (Zero Human Inputs)", "p_dd", TEAL, "-", 2.3),
        ("Human + AI Blend (FEWS NET + Hybrid)", "p_ha", RUST, "-", 2.7),
    ]:
        p = on[col].to_numpy(dtype=np.float64) + rng.uniform(-1e-9, 1e-9, size=len(on))
        order = np.argsort(-p)
        y_ord = y[order]
        recs = []
        for b in budgets:
            k = max(1, int(round(b * len(y_ord))))
            recs.append(float(y_ord[:k].sum() / max(1, y.sum())) * 100.0)
        ax1.plot(budgets * 100.0, recs, label=lbl, color=color, linestyle=ls, linewidth=lw)

    # Plot FEWS NET Official Human Forecast operating point (exact binary alert rate & recall)
    fx = aud["fews_alert_rate"] * 100.0
    fy = aud["fews_human_recall"] * 100.0
    ax1.scatter([fx], [fy], color=GOLD, edgecolor=INK, s=110, zorder=6, marker="D", label=f"FEWS NET Human Forecast ({fx:.1f}% alerts -> {fy:.1f}% recall)")

    ax1.set_title(f"A. Catching NEW Food Crises 4 Months Early (2023–2026 OOS)\nDistricts Currently at IPC 1–2 Transitioning to IPC 3+ (N={len(on):,}, {int(y.sum()):,} onsets)", fontsize=10.0, fontweight="bold", loc="left", pad=10)
    ax1.set_xlabel("Subnational Districts Flagged for Anticipatory Action (%)", fontsize=9.3)
    ax1.set_ylabel("New Crisis/Emergency Onsets Caught (%)", fontsize=9.3)
    ax1.set_xlim(2, 30)
    ax1.set_ylim(0, 95)
    ax1.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.0, loc="lower right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Model LogLoss & ROC-AUC Comparison on New Crisis Onset (2023-2026) + Zero-Shot Leave-Sahel-Out
    on_rows = res["temporal_onset"]
    keep_names = {
        "Persistence (IPC_cur only)": "Persistence\n(Today's IPC)",
        "FEWS NET Official Human Forecast": "FEWS NET\nHuman Experts",
        "GBDT (IPC History Only)": "GBDT\n(IPC Only)",
        "GBDT (+Food Prices +Climate)": "GBDT (+Prices\n+Climate)",
        "Data-Driven Hybrid (No Human)": "Pure AI Hybrid\n(No Human)",
        "Human + AI Blend (FEWS + Hybrid)": "Human + AI\nBlend",
    }
    cols_b = {
        "Persistence (IPC_cur only)": SLATE,
        "FEWS NET Official Human Forecast": GOLD,
        "GBDT (IPC History Only)": "#5B8C85",
        "GBDT (+Food Prices +Climate)": TEAL,
        "Data-Driven Hybrid (No Human)": "#2D5A7B",
        "Human + AI Blend (FEWS + Hybrid)": RUST,
    }
    lbs, aucs, lls, cs = [], [], [], []
    for r in on_rows:
        if r["model"] in keep_names:
            lbs.append(keep_names[r["model"]])
            aucs.append(r["roc_auc"])
            lls.append(r["logloss"])
            cs.append(cols_b[r["model"]])

    x = np.arange(len(lbs))
    bars = ax2.bar(x, aucs, width=0.60, color=cs, edgecolor=INK, linewidth=0.5)
    for bar, a, ll in zip(bars, aucs, lls):
        ax2.text(bar.get_x() + bar.get_width() / 2, a + 0.012, f"{a:.3f}\n(LL {ll:.3f})", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=INK)
    ax2.set_title("B. New-Crisis Onset Discrimination (2023–2026 Frozen OOS)\nROC-AUC & LogLoss (Lower LL / Higher AUC = Better)", fontsize=10.0, fontweight="bold", loc="left", pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbs, fontsize=8.0)
    ax2.set_ylabel("ROC-AUC on New IPC 3+ Transitions", fontsize=9.3)
    ax2.set_ylim(0.50, min(1.0, max(aucs) + 0.12))
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Auditing FEWS NET Human Famine Forecasts vs Open Market-Price & Climate ML (10 Countries)", fontsize=13.0, fontweight="bold", x=0.07, ha="left", y=0.95)
    fig.subplots_adjust(bottom=0.16)
    fig.text(
        0.07, 0.015,
        "Metric: IPC 3+ = Crisis or worse food insecurity (4-month lead); ROC-AUC (higher = better) and LogLoss / LL (lower = better probability calibration).\n"
        "Sources: FEWS NET Data Warehouse (IPC Current Situation, Near/Medium Projections, Retail Staple Prices) + NASA POWER (2014–2026). Strictly trained <=2022, frozen OOS 2023–2026.",
        fontsize=7.6, color=MUTED,
    )
    p = OUT_DIR / "01_famine_early_warning_audit.png"
    fig.savefig(p)
    plt.close(fig)
    print(f"Saved {p}")


if __name__ == "__main__":
    main()
