# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "pyarrow"]
# ///
"""Idea #53 Step 2: Build strict zero-leakage spatio-temporal IPC 3+ early-warning dataset & sequences.

Pairs every subnational district/livelihood-zone (`fnid`) Current Situation assessment at date T
with the next realized Current Situation assessment T_next (75-185 days later, ~4-month lead time):
  - Strictly causal features <= T:
      * District IPC trajectory (current, lag1, lag2, 12m trend, 24m max, country contagion share, seasonality)
      * FEWS NET local retail staple food price inflation (YoY, 3m surge, 24m z-score strictly <= T)
      * NASA POWER 90d & 180d rainfall drought z-scores + 90d heat anomaly strictly <= T
  - Strictly offline human-expert benchmark published AT date T (NEVER used in pure data-driven models!):
      * FEWS NET official Near-Term / Medium-Term Projection for T_next
  - 6-step temporal sequence tensor (N, 6, 11) for PyTorch FamineWarningNet on Colab GPU
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data-raw" / "famine-early-warning"
SEQ_LEN = 6


def build_monthly_price_index(pr: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal country-month staple food inflation metrics."""
    if len(pr) == 0:
        return pd.DataFrame(columns=["country_code", "ym", "price_yoy_med", "price_yoy_p75", "price_3m_med", "price_z24_med", "n_series"])
    pr = pr.copy()
    pr["dt"] = pd.to_datetime(pr["period_date"], errors="coerce")
    pr = pr.dropna(subset=["dt", "value"])
    pr["ym"] = pr["dt"].dt.to_period("M").dt.to_timestamp()
    # Aggregate to unique (country, market, product, month)
    g = pr.groupby(["country_code", "market", "product", "ym"], as_index=False)["value"].median()
    g = g.sort_values(["country_code", "market", "product", "ym"]).reset_index(drop=True)
    g["log_p"] = np.log(g["value"].clip(lower=1e-3))

    # Reindex each series monthly up to gap<=2m to compute exact 3m, 12m, and 24m rolling causal stats
    out_chunks = []
    for (cc, mkt, prod), sub in g.groupby(["country_code", "market", "product"], sort=False):
        if len(sub) < 12:
            continue
        sub = sub.set_index("ym").sort_index()
        full_idx = pd.date_range(sub.index.min(), sub.index.max(), freq="MS")
        lp = sub["log_p"].reindex(full_idx).ffill(limit=2)
        yoy = lp - lp.shift(12)
        m3 = lp - lp.shift(3)
        mu24 = lp.shift(1).rolling(24, min_periods=10).mean()
        sd24 = lp.shift(1).rolling(24, min_periods=10).std().clip(lower=0.05)
        z24 = (lp - mu24) / sd24
        res = pd.DataFrame({
            "country_code": cc,
            "ym": full_idx,
            "yoy": yoy.to_numpy(),
            "m3": m3.to_numpy(),
            "z24": z24.to_numpy(),
        })
        out_chunks.append(res.dropna(subset=["yoy"]))

    if not out_chunks:
        return pd.DataFrame(columns=["country_code", "ym", "price_yoy_med", "price_yoy_p75", "price_3m_med", "price_z24_med", "n_series"])

    ser = pd.concat(out_chunks, ignore_index=True)
    # Clip extreme hyperinflation/unit glitches to keep ratios sane
    ser["yoy"] = ser["yoy"].clip(-1.5, 2.5)
    ser["m3"] = ser["m3"].clip(-1.0, 1.5)
    ser["z24"] = ser["z24"].clip(-4.0, 5.0)

    agg = ser.groupby(["country_code", "ym"], as_index=False).agg(
        price_yoy_med=("yoy", "median"),
        price_yoy_p75=("yoy", lambda x: float(np.nanpercentile(x, 75))),
        price_3m_med=("m3", "median"),
        price_z24_med=("z24", "median"),
        n_series=("yoy", "count"),
    )
    return agg


def build_daily_climate_anomalies(cl: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal trailing 90d/180d rainfall z-score and 90d temperature anomaly per country-date."""
    out = []
    for cc, g in cl.groupby("country_code", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        g["rain_90d"] = g["precip_mm"].rolling(90, min_periods=30).sum()
        g["rain_180d"] = g["precip_mm"].rolling(180, min_periods=60).sum()
        g["temp_90d"] = g["temp_c"].rolling(90, min_periods=30).mean()
        g["doy"] = g["date"].dt.day_of_year
        g["year"] = g["date"].dt.year

        # Strictly baseline-only (2012-2019) climatology by day-of-year so ZERO 2020-2026 future peek!
        base = g[g["year"] <= 2019].groupby("doy").agg(
            r90_mu=("rain_90d", "mean"),
            r90_sd=("rain_90d", "std"),
            r180_mu=("rain_180d", "mean"),
            r180_sd=("rain_180d", "std"),
            t90_mu=("temp_90d", "mean"),
        ).reset_index()
        g = g.merge(base, on="doy", how="left")
        g["rain_90d_z"] = ((g["rain_90d"] - g["r90_mu"]) / g["r90_sd"].clip(lower=10.0)).clip(-4.0, 4.0)
        g["rain_180d_z"] = ((g["rain_180d"] - g["r180_mu"]) / g["r180_sd"].clip(lower=15.0)).clip(-4.0, 4.0)
        g["temp_90d_anom"] = (g["temp_90d"] - g["t90_mu"]).clip(-4.0, 4.0)
        out.append(g[["country_code", "date", "rain_90d_z", "rain_180d_z", "temp_90d_anom"]])
    return pd.concat(out, ignore_index=True)


def main() -> None:
    t0 = time.time()
    ipc = pd.read_parquet(RAW_DIR / "fews_ipc_10countries.parquet")
    pr = pd.read_parquet(RAW_DIR / "fews_prices_10countries.parquet")
    cl = pd.read_parquet(RAW_DIR / "nasa_climate_10countries.parquet")
    print(f"Loaded raw: IPC={len(ipc):,}, Prices={len(pr):,}, Climate={len(cl):,}")

    # Filter strictly valid IPC phases 1..5 and subnational units (exclude whole-country summary rows where fnid == country_code)
    ipc = ipc[(ipc["value"] >= 1.0) & (ipc["value"] <= 5.0)].copy()
    ipc = ipc[ipc["fnid"].astype(str) != ipc["country_code"].astype(str)].copy()
    ipc["rep_dt"] = pd.to_datetime(ipc["reporting_date"], errors="coerce")
    ipc = ipc.dropna(subset=["rep_dt"]).copy()

    # 1. Realized Current Situation (CS) panel
    cs = ipc[ipc["scenario_name"] == "Current Situation"].copy()
    cs = cs.groupby(["country_code", "country", "fnid", "geographic_unit_name", "rep_dt"], as_index=False)["value"].max()
    cs = cs.sort_values(["fnid", "rep_dt"]).reset_index(drop=True)
    # Keep subnational units with at least 6 historical assessments
    fnid_counts = cs.groupby("fnid")["rep_dt"].count()
    valid_fnids = set(fnid_counts[fnid_counts >= 6].index)
    cs = cs[cs["fnid"].isin(valid_fnids)].copy()
    print(f"Clean subnational CS rows: {len(cs):,} across {cs['fnid'].nunique():,} districts/zones in {cs['country_code'].nunique()} countries")

    # Country-date aggregate IPC 3+ contagion share (strictly as-of rep_dt!)
    cty_agg = cs.groupby(["country_code", "rep_dt"], as_index=False).agg(
        cty_ipc3_share=("value", lambda x: float((x >= 3.0).mean())),
        cty_ipc_mean=("value", "mean"),
        cty_n_units=("value", "count"),
    )
    cs = cs.merge(cty_agg, on=["country_code", "rep_dt"], how="left")

    # 2. Index FEWS NET Official Human Projections (Near Term & Medium Term) published AT rep_dt
    proj = ipc[ipc["scenario_name"].isin(["Near Term Projection", "Medium Term Projection"])].copy()
    proj["p_start"] = pd.to_datetime(proj["projection_start"], errors="coerce")
    proj["p_end"] = pd.to_datetime(proj["projection_end"], errors="coerce")
    # Pivot cleanly per (fnid, rep_dt): near_proj and med_proj (take max if duplicates)
    near = proj[proj["scenario_name"] == "Near Term Projection"].groupby(["fnid", "rep_dt"], as_index=False)["value"].max().rename(columns={"value": "fews_near_proj"})
    med = proj[proj["scenario_name"] == "Medium Term Projection"].groupby(["fnid", "rep_dt"], as_index=False)["value"].max().rename(columns={"value": "fews_med_proj"})
    cs = cs.merge(near, on=["fnid", "rep_dt"], how="left").merge(med, on=["fnid", "rep_dt"], how="left")

    # 3. Build causal monthly food price inflation & daily climate anomalies
    price_idx = build_monthly_price_index(pr)
    clim_idx = build_daily_climate_anomalies(cl)
    print(f"Built price index ({len(price_idx):,} country-months) and climate anomalies ({len(clim_idx):,} country-days) in {time.time()-t0:.1f}s")

    # Merge prices strictly using reporting month (or previous month via merge_asof backward!)
    cs["rep_dt_ns"] = cs["rep_dt"]
    price_idx = price_idx.sort_values("ym")
    clim_idx = clim_idx.sort_values("date")

    cs_merged_list = []
    for cc, g in cs.groupby("country_code", sort=False):
        g = g.sort_values("rep_dt")
        p_cc = price_idx[price_idx["country_code"] == cc].drop(columns=["country_code"]).sort_values("ym")
        c_cc = clim_idx[clim_idx["country_code"] == cc].drop(columns=["country_code"]).sort_values("date")
        if len(p_cc):
            g = pd.merge_asof(g, p_cc, left_on="rep_dt", right_on="ym", direction="backward", tolerance=pd.Timedelta(days=95))
        else:
            for col in ("price_yoy_med", "price_yoy_p75", "price_3m_med", "price_z24_med", "n_series"):
                g[col] = np.nan
        if len(c_cc):
            g = pd.merge_asof(g, c_cc, left_on="rep_dt", right_on="date", direction="backward", tolerance=pd.Timedelta(days=10))
        else:
            for col in ("rain_90d_z", "rain_180d_z", "temp_90d_anom"):
                g[col] = np.nan
        cs_merged_list.append(g)

    panel = pd.concat(cs_merged_list, ignore_index=True).sort_values(["fnid", "rep_dt"]).reset_index(drop=True)

    # 4. Pair each assessment T with the next realized assessment T_next in [75, 185] days (~4-month early warning!)
    records = []
    seqs = []

    for fnid, g in panel.groupby("fnid", sort=False):
        g = g.reset_index(drop=True)
        dts = g["rep_dt"].to_numpy()
        vals = g["value"].to_numpy(dtype=np.float64)
        cty_sh = g["cty_ipc3_share"].to_numpy(dtype=np.float64)
        pyoy = g["price_yoy_med"].to_numpy(dtype=np.float64)
        pm3 = g["price_3m_med"].to_numpy(dtype=np.float64)
        r90 = g["rain_90d_z"].to_numpy(dtype=np.float64)
        t90 = g["temp_90d_anom"].to_numpy(dtype=np.float64)
        n_rows = len(g)

        for i in range(n_rows - 1):
            # Find the earliest subsequent assessment falling in [75, 185] days
            t_i = dts[i]
            j_match = -1
            lead_days = -1
            for j in range(i + 1, min(n_rows, i + 5)):
                dd = int((dts[j] - t_i) / np.timedelta64(1, "D"))
                if 75 <= dd <= 185:
                    j_match = j
                    lead_days = dd
                    break
                if dd > 185:
                    break
            if j_match < 0:
                continue

            # Historical features strictly <= i
            ipc_cur = float(vals[i])
            ipc_lag1 = float(vals[i - 1]) if i >= 1 else ipc_cur
            ipc_lag2 = float(vals[i - 2]) if i >= 2 else ipc_lag1
            ipc_delta_1 = ipc_cur - ipc_lag1
            # Past 24-month max & mean IPC (strictly <= i)
            w24_mask = ((t_i - dts[: i + 1]) / np.timedelta64(1, "D")) <= 730
            ipc_max_24m = float(np.max(vals[: i + 1][w24_mask]))
            ipc_mean_24m = float(np.mean(vals[: i + 1][w24_mask]))
            # Consecutive assessments in IPC 3+ up to i
            streak3 = 0
            for k in range(i, -1, -1):
                if vals[k] >= 3.0:
                    streak3 += 1
                else:
                    break

            # Select matching FEWS NET human forecast published AT T (near term if <=125d, else med term, with fallback)
            fn_near = g["fews_near_proj"].iloc[i]
            fn_med = g["fews_med_proj"].iloc[i]
            if lead_days <= 125:
                fews_human_proj = fn_near if pd.notna(fn_near) else fn_med
            else:
                fews_human_proj = fn_med if pd.notna(fn_med) else fn_near

            rep_ts = pd.Timestamp(t_i)
            mo = rep_ts.month
            # Target: realized IPC >= 3 at T_next
            ipc_next = float(vals[j_match])
            y_ipc3_next = int(ipc_next >= 3.0)

            # Build 6-step sequence ending at i (left-padded with zeros; mask_valid is last channel)
            seq = np.zeros((SEQ_LEN, 11), dtype=np.float32)
            for s_pos in range(SEQ_LEN):
                idx = i - (SEQ_LEN - 1 - s_pos)
                if idx >= 0:
                    prev_v = vals[idx - 1] if idx > 0 else vals[idx]
                    d_prev = float((dts[idx] - dts[idx - 1]) / np.timedelta64(1, "D")) if idx > 0 else 120.0
                    m_idx = pd.Timestamp(dts[idx]).month
                    seq[s_pos, 0] = float(vals[idx]) / 5.0
                    seq[s_pos, 1] = float(vals[idx] - prev_v) / 2.0
                    seq[s_pos, 2] = float(cty_sh[idx]) if np.isfinite(cty_sh[idx]) else 0.0
                    seq[s_pos, 3] = min(d_prev, 365.0) / 180.0
                    seq[s_pos, 4] = math.sin(2.0 * math.pi * m_idx / 12.0)
                    seq[s_pos, 5] = math.cos(2.0 * math.pi * m_idx / 12.0)
                    seq[s_pos, 6] = float(pyoy[idx]) if np.isfinite(pyoy[idx]) else 0.0
                    seq[s_pos, 7] = float(pm3[idx]) if np.isfinite(pm3[idx]) else 0.0
                    seq[s_pos, 8] = float(r90[idx]) / 3.0 if np.isfinite(r90[idx]) else 0.0
                    seq[s_pos, 9] = float(t90[idx]) / 3.0 if np.isfinite(t90[idx]) else 0.0
                    seq[s_pos, 10] = 1.0

            records.append({
                "country_code": str(g["country_code"].iloc[i]),
                "country": str(g["country"].iloc[i]),
                "fnid": str(fnid),
                "district": str(g["geographic_unit_name"].iloc[i]),
                "rep_date": rep_ts.strftime("%Y-%m-%d"),
                "target_date": pd.Timestamp(dts[j_match]).strftime("%Y-%m-%d"),
                "rep_year": int(rep_ts.year),
                "target_year": int(pd.Timestamp(dts[j_match]).year),
                "lead_days": int(lead_days),
                "sin_mo": math.sin(2.0 * math.pi * mo / 12.0),
                "cos_mo": math.cos(2.0 * math.pi * mo / 12.0),
                "ipc_cur": ipc_cur,
                "ipc_lag1": ipc_lag1,
                "ipc_lag2": ipc_lag2,
                "ipc_delta_1": ipc_delta_1,
                "ipc_max_24m": ipc_max_24m,
                "ipc_mean_24m": ipc_mean_24m,
                "streak_ipc3": streak3,
                "cty_ipc3_share": float(cty_sh[i]),
                "cty_ipc_mean": float(g["cty_ipc_mean"].iloc[i]),
                "price_yoy_med": float(pyoy[i]) if np.isfinite(pyoy[i]) else np.nan,
                "price_yoy_p75": float(g["price_yoy_p75"].iloc[i]) if pd.notna(g["price_yoy_p75"].iloc[i]) else np.nan,
                "price_3m_med": float(pm3[i]) if np.isfinite(pm3[i]) else np.nan,
                "price_z24_med": float(g["price_z24_med"].iloc[i]) if pd.notna(g["price_z24_med"].iloc[i]) else np.nan,
                "rain_90d_z": float(r90[i]) if np.isfinite(r90[i]) else np.nan,
                "rain_180d_z": float(g["rain_180d_z"].iloc[i]) if pd.notna(g["rain_180d_z"].iloc[i]) else np.nan,
                "temp_90d_anom": float(t90[i]) if np.isfinite(t90[i]) else np.nan,
                "fews_human_proj": float(fews_human_proj) if pd.notna(fews_human_proj) else np.nan,
                "ipc_next": ipc_next,
                "y_ipc3_next": y_ipc3_next,
            })
            seqs.append(seq)

    out_df = pd.DataFrame(records)
    seq_arr = np.stack(seqs, axis=0)
    out_df.to_parquet(RAW_DIR / "famine_ipc_dataset.parquet", index=False)
    np.savez_compressed(RAW_DIR / "famine_sequences.npz", X_seq=seq_arr)

    print(f"\nBuilt Famine Early Warning dataset in {time.time()-t0:.1f}s:")
    print(f"  Rows: {len(out_df):,} across {out_df['fnid'].nunique():,} subnational districts in {out_df['country_code'].nunique()} countries")
    print(f"  Overall IPC 3+ rate: {out_df['y_ipc3_next'].mean()*100:.1f}% | FEWS Human Forecast coverage: {out_df['fews_human_proj'].notna().mean()*100:.1f}%")
    print(f"  Price coverage: {out_df['price_yoy_med'].notna().mean()*100:.1f}% | Climate coverage: {out_df['rain_90d_z'].notna().mean()*100:.1f}%")
    # Deterioration onset stats (IPC < 3 -> IPC >= 3)
    det = out_df[out_df["ipc_cur"] < 3.0]
    print(f"  New Crisis Onset subset (IPC_cur < 3): N={len(det):,} | transitions into IPC 3+: {det['y_ipc3_next'].sum():,} ({det['y_ipc3_next'].mean()*100:.1f}%)")
    print("\nBy split (train <=2022 vs frozen OOS 2023-2026):")
    out_df["split"] = np.where(out_df["target_year"] <= 2022, "train_<=2022", "oos_2023_2026")
    print(out_df.groupby("split").agg(n=("y_ipc3_next", "count"), ipc3_rate=("y_ipc3_next", "mean"), fews_cov=("fews_human_proj", lambda s: s.notna().mean())))


if __name__ == "__main__":
    main()
