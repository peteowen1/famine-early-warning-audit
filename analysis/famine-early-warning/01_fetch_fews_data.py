# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "pyarrow"]
# ///
"""Idea #53 (formerly #38) Step 1: Fetch public keyless FEWS NET IPC phases, local market staple prices,
and NASA POWER daily rainfall/temperature across 10 major African food-crisis countries (2014-2026).

All raw data is cached in gitignored data-raw/famine-early-warning/.
"""
from __future__ import annotations

import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data-raw" / "famine-early-warning"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# 10 major Sub-Saharan Africa FEWS NET crisis countries with dense 2014-2026 IPC & local market histories
COUNTRIES = [
    {"cc": "SO", "name": "Somalia",      "lat":  5.15, "lon": 46.20, "region": "East Africa"},
    {"cc": "SS", "name": "South Sudan",  "lat":  7.50, "lon": 30.00, "region": "East Africa"},
    {"cc": "ET", "name": "Ethiopia",     "lat":  8.98, "lon": 38.76, "region": "East Africa"},
    {"cc": "KE", "name": "Kenya",        "lat":  1.29, "lon": 37.90, "region": "East Africa"},
    {"cc": "ML", "name": "Mali",         "lat": 14.50, "lon": -4.00, "region": "West Africa"},
    {"cc": "BF", "name": "Burkina Faso", "lat": 12.37, "lon": -1.52, "region": "West Africa"},
    {"cc": "NE", "name": "Niger",        "lat": 14.00, "lon":  7.00, "region": "West Africa"},
    {"cc": "TD", "name": "Chad",         "lat": 12.10, "lon": 18.70, "region": "West Africa"},
    {"cc": "MW", "name": "Malawi",       "lat": -13.96, "lon": 33.77, "region": "Southern Africa"},
    {"cc": "MZ", "name": "Mozambique",   "lat": -16.50, "lon": 36.50, "region": "Southern Africa"},
]

STAPLE_PAT = r"(maize|sorghum|millet|rice|wheat|teff|beans|cassava)"


def fetch_fews_ipc(cc: str) -> pd.DataFrame:
    out_p = RAW_DIR / f"ipc_{cc}.parquet"
    if out_p.exists():
        return pd.read_parquet(out_p)
    url = f"https://fdw.fews.net/api/ipcphase/?format=csv&country_code={cc}&start_date=2014-01-01"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "impactverse-famine-53/1.0"})
            with urllib.request.urlopen(req, timeout=90) as r:
                raw = r.read().decode("utf-8-sig")
            keep = [
                "country", "country_code", "geographic_unit_name", "geographic_unit_full_name",
                "unit_type", "fnid", "scenario_name", "reporting_date",
                "projection_start", "projection_end", "value", "is_allowing_for_assistance",
            ]
            df = pd.read_csv(io.StringIO(raw), usecols=lambda c: c in keep, low_memory=False)
            df["value"] = pd.to_numeric(df["value"], errors="coerce")
            df = df.dropna(subset=["fnid", "reporting_date", "value"]).copy()
            df["scenario_name"] = df["scenario_name"].astype(str).str.strip()
            df.to_parquet(out_p, index=False)
            return df
        except Exception as e:
            if attempt == 2:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch_fews_prices(cc: str) -> pd.DataFrame:
    out_p = RAW_DIR / f"prices_{cc}.parquet"
    if out_p.exists():
        return pd.read_parquet(out_p)
    # Fetch retail local staple cereal/legume monthly prices via FEWS NET FDW
    url = (
        f"https://fdw.fews.net/api/marketpricefacts/?format=csv&country_code={cc}"
        "&start_date=2013-01-01&price_type=Retail&fields=simple"
    )
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "impactverse-famine-53/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                raw = r.read().decode("utf-8-sig", "ignore")
            keep = ["country", "admin_1", "admin_2", "market", "product", "period_date", "value", "currency"]
            df = pd.read_csv(io.StringIO(raw), usecols=lambda c: c in keep, low_memory=False)
            df["value"] = pd.to_numeric(df["value"], errors="coerce")
            df = df.dropna(subset=["period_date", "value", "product"]).copy()
            df = df[df["value"] > 0].copy()
            # Filter strictly to core staple foods (maize, sorghum, millet, rice, wheat, teff, beans, cassava)
            df = df[df["product"].astype(str).str.contains(STAPLE_PAT, case=False, regex=True, na=False)].copy()
            df["country_code"] = cc
            df.to_parquet(out_p, index=False)
            return df
        except Exception as e:
            if attempt == 2:
                print(f"  WARN prices {cc} failed: {e}")
                empty = pd.DataFrame(columns=["country_code", "admin_1", "market", "product", "period_date", "value"])
                empty.to_parquet(out_p, index=False)
                return empty
            time.sleep(2.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch_nasa_climate(c: dict) -> pd.DataFrame:
    cc = c["cc"]
    out_p = RAW_DIR / f"climate_{cc}.parquet"
    if out_p.exists():
        return pd.read_parquet(out_p)
    url = (
        "https://power.larc.nasa.gov/api/temporal/daily/point"
        f"?parameters=PRECTOTCORR,T2M&community=RE&longitude={c['lon']:.2f}&latitude={c['lat']:.2f}"
        "&start=20120101&end=20261130&format=JSON"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "impactverse-famine-53/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.loads(r.read().decode("utf-8"))
    pm = d["properties"]["parameter"]
    dates = sorted(pm["PRECTOTCORR"].keys())
    df = pd.DataFrame({
        "country_code": cc,
        "date": pd.to_datetime(dates, format="%Y%m%d"),
        "precip_mm": [float(pm["PRECTOTCORR"][k]) for k in dates],
        "temp_c": [float(pm["T2M"][k]) for k in dates],
    })
    for col in ("precip_mm", "temp_c"):
        df.loc[df[col] < -90, col] = np.nan
        df[col] = df[col].interpolate(limit_direction="both")
    df.to_parquet(out_p, index=False)
    return df


def main() -> None:
    t0 = time.time()
    print(f"Fetching FEWS NET IPC + Retail Staple Prices + NASA POWER climate for {len(COUNTRIES)} crisis countries...")

    ipc_dfs, price_dfs, clim_dfs = [], [], []
    with ThreadPoolExecutor(max_workers=4) as ex:
        f_ipc = {ex.submit(fetch_fews_ipc, c["cc"]): c["cc"] for c in COUNTRIES}
        f_clim = {ex.submit(fetch_nasa_climate, c): c["cc"] for c in COUNTRIES}
        for fut in as_completed(f_ipc):
            cc = f_ipc[fut]
            df = fut.result()
            ipc_dfs.append(df)
            print(f"  IPC {cc}: {len(df):,} rows | fnids={df['fnid'].nunique()} | range={df['reporting_date'].min()}..{df['reporting_date'].max()}")
        for fut in as_completed(f_clim):
            clim_dfs.append(fut.result())

    print(f"IPC + Climate fetched in {time.time()-t0:.1f}s. Fetching FEWS NET retail staple prices...")
    with ThreadPoolExecutor(max_workers=3) as ex:
        f_pr = {ex.submit(fetch_fews_prices, c["cc"]): c["cc"] for c in COUNTRIES}
        for fut in as_completed(f_pr):
            cc = f_pr[fut]
            df = fut.result()
            price_dfs.append(df)
            print(f"  Prices {cc}: {len(df):,} staple rows | markets={df['market'].nunique() if len(df) else 0}")

    all_ipc = pd.concat(ipc_dfs, ignore_index=True)
    all_pr = pd.concat(price_dfs, ignore_index=True)
    all_cl = pd.concat(clim_dfs, ignore_index=True)

    all_ipc.to_parquet(RAW_DIR / "fews_ipc_10countries.parquet", index=False)
    all_pr.to_parquet(RAW_DIR / "fews_prices_10countries.parquet", index=False)
    all_cl.to_parquet(RAW_DIR / "nasa_climate_10countries.parquet", index=False)
    print(f"\nALL FETCHED in {time.time()-t0:.1f}s:")
    print(f"  IPC rows:     {len(all_ipc):,} ({all_ipc['fnid'].nunique():,} subnational units)")
    print(f"  Price rows:   {len(all_pr):,}")
    print(f"  Climate rows: {len(all_cl):,}")


if __name__ == "__main__":
    main()
