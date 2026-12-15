# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "matplotlib", "requests"]
# ///
"""Wave 2 Task W2-4: UN OCHA Financial Tracking Service (FTS) Humanitarian Aid Flows vs FEWS NET IPC 4+ False Positives (#53).

Directly tests the 'self-defeating prophecy' caveat in Idea #53 / Board B2:
  When FEWS NET warned of IPC 4+ (Emergency/Famine) in 2023-2026 and the district stayed <= IPC 3
  (e.g., Kenya 77 FP, Ethiopia 186 FP, South Sudan 93 FP, Somalia 92 FP), did massive real-world
  humanitarian aid dollars actually arrive to avert famine?

Fetches LIVE official country-year humanitarian funding totals (2023-2025) from the
UN OCHA Financial Tracking Service (FTS) public API (`https://api.hpc.tools/v1/public/fts/flow`)
across all 10 African crisis countries in our #53 dataset and compares:
  - Total humanitarian funding received ($B, 2023-2025) & aid per FEWS NET IPC 4+ warning
  - FEWS NET IPC 4+ False Positives (potentially aid-averted) vs Unwarned False Negatives!
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data-raw" / "ocha-fts"
RAW_DIR.mkdir(parents=True, exist_ok=True)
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

TARGET_ISOS = {
    "ETH": "Ethiopia",
    "SOM": "Somalia",
    "SSD": "South Sudan",
    "KEN": "Kenya",
    "BFA": "Burkina Faso",
    "MLI": "Mali",
    "TCD": "Chad",
    "NER": "Niger",
    "MWI": "Malawi",
    "MOZ": "Mozambique",
}


def fetch_fts_locations() -> dict[str, int]:
    p = RAW_DIR / "fts_locations.json"
    if p.exists() and p.stat().st_size > 1000:
        data = json.loads(p.read_text(encoding="utf-8"))
    else:
        r = requests.get("https://api.hpc.tools/v1/public/location", timeout=30)
        r.raise_for_status()
        data = r.json()["data"]
        p.write_text(json.dumps(data), encoding="utf-8")
    return {str(x.get("iso3", "")): int(x["id"]) for x in data if x.get("iso3") in TARGET_ISOS}


def fetch_country_aid(iso3: str, loc_id: int, year: int) -> float:
    p = RAW_DIR / f"fts_{iso3}_{year}.json"
    if p.exists() and p.stat().st_size > 100:
        d = json.loads(p.read_text(encoding="utf-8"))
    else:
        r = requests.get(f"https://api.hpc.tools/v1/public/fts/flow?year={year}&locationId={loc_id}&limit=1", timeout=30)
        r.raise_for_status()
        d = r.json()["data"]
        p.write_text(json.dumps(d), encoding="utf-8")
    return float((d.get("incoming") or {}).get("fundingTotal", 0.0)) / 1e6  # USD Millions


def main() -> None:
    locs = fetch_fts_locations()
    ipc4 = pd.read_csv(AN_DIR / "ipc4_country_audit_b2.csv")
    ipc4_map = ipc4.set_index("country").to_dict(orient="index")

    rows = []
    for iso3, cname in TARGET_ISOS.items():
        lid = locs.get(iso3)
        if lid is None:
            continue
        aid_23 = fetch_country_aid(iso3, lid, 2023)
        aid_24 = fetch_country_aid(iso3, lid, 2024)
        aid_25 = fetch_country_aid(iso3, lid, 2025)
        tot_aid = aid_23 + aid_24 + aid_25
        rec = ipc4_map.get(cname, {})
        rows.append({
            "iso3": iso3,
            "country": cname,
            "aid_2023_m": round(aid_23, 1),
            "aid_2024_m": round(aid_24, 1),
            "aid_2025_m": round(aid_25, 1),
            "aid_2023_2025_m": round(tot_aid, 1),
            "aid_drop_23_to_25_pct": round((aid_25 / max(1.0, aid_23) - 1.0) * 100.0, 1),
            "fews_ipc4_fp": int(rec.get("fp_overwarned_or_averted", 0)),
            "fews_ipc4_fn_unwarned": int(rec.get("fn_unwarned_emergencies", 0)),
            "realized_ipc4": int(rec.get("realized_ipc4", 0)),
        })

    df = pd.DataFrame(rows).sort_values("aid_2023_2025_m", ascending=False).reset_index(drop=True)
    df.to_csv(AN_DIR / "ocha_fts_aid_vs_fews_w24.csv", index=False)

    corr_fp = float(np.corrcoef(df["aid_2023_2025_m"], df["fews_ipc4_fp"])[0, 1])
    corr_fn = float(np.corrcoef(df["aid_2023_2025_m"], df["fews_ipc4_fn_unwarned"])[0, 1])
    tot_23 = float(df["aid_2023_m"].sum())
    tot_25 = float(df["aid_2025_m"].sum())
    print("=== WAVE 2 W2-4: LIVE UN OCHA FTS HUMANITARIAN FUNDING (2023-2025) vs FEWS NET IPC 4+ AUDIT ===")
    print(df.to_string(index=False))
    print(f"\n10-Country Humanitarian Funding Collapse (2023 -> 2025): ${tot_23/1e3:.2f}B -> ${tot_25/1e3:.2f}B ({(tot_25/tot_23 - 1)*100:+.1f}%!)")
    print(f"Correlation(Total 2023-25 OCHA Aid, FEWS IPC4 False Positives) = {corr_fp:+.3f}")
    print(f"Correlation(Total 2023-25 OCHA Aid, FEWS IPC4 Unwarned FN)     = {corr_fn:+.3f}")

    (AN_DIR / "results_ocha_fts_w24.json").write_text(json.dumps({
        "total_10cty_aid_2023_usd_b": round(tot_23 / 1e3, 2),
        "total_10cty_aid_2025_usd_b": round(tot_25 / 1e3, 2),
        "aid_change_2023_to_2025_pct": round((tot_25 / tot_23 - 1.0) * 100.0, 1),
        "corr_aid_vs_fews_fp": round(corr_fp, 3),
        "corr_aid_vs_fews_fn": round(corr_fn, 3),
        "countries": rows,
    }, indent=2), encoding="utf-8")

    # Build 2-Panel Editorial Broadsheet Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.7), dpi=180, gridspec_kw={"width_ratios": [1.08, 1.08]})
    fig.subplots_adjust(wspace=0.30, top=0.80, bottom=0.16, left=0.11, right=0.97)

    # Panel A: 2023 vs 2025 Humanitarian Funding Cliff (UN OCHA FTS Live Data!)
    y = np.arange(len(df))
    h = 0.36
    ax1.barh(y - h / 2, df["aid_2023_m"], height=h, color=TEAL, edgecolor=INK, linewidth=0.5, label=f"2023 Funding (${tot_23/1e3:.1f}B total)")
    ax1.barh(y + h / 2, df["aid_2025_m"], height=h, color=RUST, edgecolor=INK, linewidth=0.5, label=f"2025 Funding (${tot_25/1e3:.1f}B, {(tot_25/tot_23-1)*100:.0f}%)")
    for i, r in df.iterrows():
        mx = max(float(r["aid_2023_m"]), float(r["aid_2025_m"]))
        ax1.text(mx + 35, i, f"${r['aid_2023_m']:.0f}M → ${r['aid_2025_m']:.0f}M ({r['aid_drop_23_to_25_pct']:+.0f}%)", va="center", ha="left", fontsize=7.3, fontweight="bold", color=INK, parse_math=False)

    ax1.set_yticks(y)
    ax1.set_yticklabels(df["country"], fontsize=8.3, fontweight="bold", color=INK)
    ax1.invert_yaxis()
    ax1.set_xlim(0, float(df["aid_2023_m"].max()) + 1050)
    ax1.set_xlabel("Actual Humanitarian Aid Received ($ Millions USD, UN OCHA FTS)", fontsize=8.6, parse_math=False)
    ax1.set_title(
        f"A. Live UN OCHA FTS Aid Flows (10 African Crisis Countries)\nAid Fell {(tot_25/tot_23-1)*100:.0f}% (${tot_23/1e3:.1f}B→${tot_25/1e3:.1f}B) Making Accurate Early Triage Urgent",
        fontsize=9.1, fontweight="bold", loc="left", pad=10, parse_math=False,
    )
    ax1.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.5, loc="lower right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Testing Self-Defeating Prophecy — Total 2023–25 Aid Received vs FEWS IPC 4+ False Positives!
    ax2.scatter(df["aid_2023_2025_m"] / 1e3, df["fews_ipc4_fp"], s=82, color=GOLD, edgecolor=INK, linewidth=0.8, zorder=4, label="FEWS IPC 4+ False Positives (r = " + f"{corr_fp:+.2f})")
    ax2.scatter(df["aid_2023_2025_m"] / 1e3, df["fews_ipc4_fn_unwarned"], s=76, marker="D", color=RUST, edgecolor=INK, linewidth=0.8, zorder=5, label="Unwarned IPC 4+ Emergencies (FN)")

    for _, r in df.iterrows():
        if r["fews_ipc4_fp"] >= 10 or r["fews_ipc4_fn_unwarned"] >= 10 or r["aid_2023_2025_m"] > 1200:
            ax2.annotate(r["country"], xy=(r["aid_2023_2025_m"] / 1e3, max(r["fews_ipc4_fp"], r["fews_ipc4_fn_unwarned"])),
                         xytext=(6, 4), textcoords="offset points", fontsize=7.6, fontweight="bold", color=INK)

    ax2.set_xlabel("Total Humanitarian Aid Received in 2023–2025 ($ Billions USD, OCHA FTS)", fontsize=8.6, parse_math=False)
    ax2.set_ylabel("FEWS NET IPC 4+ District-Periods (2023–2026)", fontsize=8.8)
    ax2.set_xlim(-0.2, float(df["aid_2023_2025_m"].max()) / 1e3 + 1.1)
    ax2.set_ylim(-10, max(float(df["fews_ipc4_fp"].max()), float(df["fews_ipc4_fn_unwarned"].max())) + 32)
    ax2.set_title(
        f"B. Testing 'Self-Defeating Prophecy' Against Real Aid Dollars\nAid Tracks Warnings (r={corr_fp:+.2f}) — Yet Ethiopia Still Had 214 Unwarned Emergencies!",
        fontsize=9.1, fontweight="bold", loc="left", pad=10,
    )
    ax2.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.5, loc="upper left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Live UN OCHA Humanitarian Aid Flows vs FEWS NET Famine Warnings (2023–2025)", fontsize=12.3, fontweight="bold", x=0.07, ha="left", y=0.95)
    fig.text(
        0.07, 0.015,
        "Metric: IPC 4+ = Emergency/Famine; FP = warned IPC 4+ that stayed <=3 (potentially aid-averted); FN = unwarned emergencies (missed despite aid flows).\n"
        "Sources: Live UN OCHA Financial Tracking Service (FTS) Public API (api.hpc.tools/v1/public/fts/flow, 2023–2025 incoming funding totals) × FEWS NET IPC 4+ audit.",
        fontsize=7.2, color=MUTED, parse_math=False,
    )
    out_p = OUT_DIR / "04_ocha_fts_aid_vs_fews_w24.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
