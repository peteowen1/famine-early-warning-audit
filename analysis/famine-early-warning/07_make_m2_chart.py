# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Generate Broadsheet Chart 2 for Idea #53 M2:
Country-by-Country FEWS NET Human Forecast Blind Spots & Human+AI Lift (2023-2026 Frozen OOS).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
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
    res = json.loads((AN_DIR / "results_famine_m2.json").read_text(encoding="utf-8"))
    cdf = pd.DataFrame(res["country_audit_2023_2026"])

    # Sort countries by FEWS NET new-crisis onset recall (lowest at top to highlight blind spots)
    cdf = cdf.sort_values("fews_onset_recall_pct", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(cdf))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.2), dpi=180, sharey=True)
    fig.subplots_adjust(wspace=0.14, top=0.81, bottom=0.16, left=0.12, right=0.97)

    # Panel A: FEWS NET New-Crisis Onset Recall (%) + overall bias callout
    colors_a = [RUST if r < 15.0 else (GOLD if r < 45.0 else TEAL) for r in cdf["fews_onset_recall_pct"]]
    bars = ax1.barh(y_pos, cdf["fews_onset_recall_pct"], height=0.60, color=colors_a, edgecolor=INK, linewidth=0.5)
    for idx, row in cdf.iterrows():
        rec = row["fews_onset_recall_pct"]
        npos = int(row["onset_n_pos"])
        bias = row["fews_bias_pp"]
        sign = "+" if bias >= 0 else ""
        ax1.text(
            rec + 1.4, idx,
            f"{rec:.1f}%  ({npos} onsets | bias {sign}{bias:.1f} pp)",
            va="center", ha="left", fontsize=8.1, color=INK, fontweight="bold" if rec < 15 else "normal",
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"{r['country']} ({r['cc']})" for _, r in cdf.iterrows()], fontsize=9.2, fontweight="bold", color=INK)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 130)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("New Food-Crisis Onsets Caught 4 Months Early by FEWS NET (%)", fontsize=9.2)
    ax1.set_title("A. FEWS NET New-Crisis Blind Spots by Country (2023–2026)\n% of IPC <3 -> 3+ Transitions Flagged | Overall Warning Bias (pp)", fontsize=9.8, fontweight="bold", loc="left", pad=10)
    ax1.grid(axis="y", visible=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Dumbbell chart of ROC-AUC (FEWS NET Human Experts -> M2 Human+AI Blend) + LogLoss delta
    for idx, row in cdf.iterrows():
        a_f = row["auc_fews"]
        a_h = row["auc_human_ai"]
        c_seg = TEAL if a_h >= a_f else RUST
        ax2.plot([a_f, a_h], [idx, idx], color=c_seg, linewidth=2.4, zorder=2)

    ax2.scatter(cdf["auc_fews"], y_pos, color=GOLD, edgecolor=INK, s=75, zorder=4, label="FEWS NET Human Experts")
    ax2.scatter(cdf["auc_human_ai"], y_pos, color=TEAL, edgecolor=INK, s=85, zorder=5, label="Human + AI Blend")

    for idx, row in cdf.iterrows():
        a_f = row["auc_fews"]
        a_h = row["auc_human_ai"]
        dll = row["delta_ll_ha"]
        right_x = max(a_f, a_h)
        dl_str = f"ΔLL {dll:+.3f}"
        ax2.text(
            right_x + 0.004, idx,
            f"{a_h:.3f} ({dl_str})",
            va="center", ha="left", fontsize=8.0,
            color=TEAL if dll < 0 else MUTED,
            fontweight="bold" if dll <= -0.015 else "normal",
        )

    ax2.set_xlim(0.80, 1.05)
    ax2.set_xticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax2.set_xlabel("All-District IPC 3+ ROC-AUC (2023–2026 Frozen OOS)", fontsize=9.2)
    ax2.set_title("B. Country-by-Country Gain from Human + AI Blend\nHigher AUC & Negative ΔLL = Better (Improves 9/10 AUC, 8/10 LogLoss)", fontsize=9.8, fontweight="bold", loc="left", pad=10)
    ax2.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.3, loc="lower left", bbox_to_anchor=(0.01, 0.02))
    ax2.grid(axis="y", visible=False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Callout on UCDP Conflict zero-shot Sahel result (placed cleanly in open left-middle whitespace)
    ax2.text(
        0.806, 5.15,
        "Zero-Shot Leave-Sahel-Out:\nUCDP Conflict + Admin1 Prices\ncut new-onset LL t = −7.35\n(p < 1e−12) & double PR-AUC\nvs FEWS NET (+102%).",
        fontsize=7.8, color=INK, va="top",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F4EFE2", edgecolor="#C8BDA8", linewidth=0.8),
    )

    fig.suptitle("Where Human Famine Forecasters Miss New Crises — and Where Open ML Helps Most", fontsize=13.0, fontweight="bold", x=0.12, ha="left", y=0.95)
    fig.text(
        0.12, 0.015,
        "Metric: IPC 3+ = Crisis or worse food insecurity; ROC-AUC & PR-AUC (higher = better); ΔLL = LogLoss change vs FEWS NET (negative = better calibration).\n"
        "Sources: FEWS NET Data Warehouse (IPC 2014–2026, 20,114 OOS district-periods), UCDP GED v25.1 via HDX (16,579 conflict events, masked post-2024), NASA POWER. Trained <=2022.",
        fontsize=7.5, color=MUTED,
    )
    out_p = OUT_DIR / "02_fews_country_bias_audit.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
