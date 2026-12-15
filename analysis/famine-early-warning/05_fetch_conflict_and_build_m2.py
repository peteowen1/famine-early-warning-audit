# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "pyarrow"]
# ///
"""Idea #53 Milestone 2 Step 1: Enrich Famine Early Warning (79,482 district-periods) with:
  1. Keyless HDX UCDP Georeferenced Conflict Events (country + subnational admin_1 fatalities,
     civilian deaths, event counts, and 90d vs prior-90d conflict surge strictly <= T)
  2. Backfilled Sahel (ML, BF, NE) FEWS NET staple food prices (dropping Retail-only restriction)
     + subnational admin_1 staple food price inflation matched to each district's province
  3. Upgraded 6 x 15 sequence tensor for Spatiotemporal FamineTransformer on Colab GPU
"""
from __future__ import annotations

import io
import json
import math
import re
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data-raw" / "famine-early-warning"
SEQ_LEN = 6

UCDP_SLUGS = {
    "SO": "somalia", "SS": "south-sudan", "ET": "ethiopia", "KE": "kenya",
    "ML": "mali", "BF": "burkina-faso", "NE": "niger", "TD": "chad", "MZ": "mozambique",
}
STAPLE_PAT = r"(?:maize|sorghum|millet|rice|wheat|teff|beans|cassava|mil\b|sorgho|ma[iï]s|riz)"


def norm_admin(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"\b(region|province|state|county|zone|prefecture|department|governorate|district)\b", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def fetch_ucdp_country(cc: str, slug: str) -> pd.DataFrame:
    out_p = RAW_DIR / f"ucdp_{cc}.parquet"
    if out_p.exists():
        return pd.read_parquet(out_p)
    pkg_url = f"https://data.humdata.org/api/3/action/package_show?id=ucdp-data-for-{slug}"
    req = urllib.request.Request(pkg_url, headers={"User-Agent": "impactverse-famine-m2/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        d = json.loads(r.read().decode("utf-8"))
    csvs = [res for res in d["result"]["resources"] if str(res.get("format", "")).upper() == "CSV" and "conflict" in str(res.get("name", "")).lower()]
    if not csvs:
        csvs = [res for res in d["result"]["resources"] if str(res.get("format", "")).upper() == "CSV"]
    csv_url = csvs[0]["url"]
    req2 = urllib.request.Request(csv_url, headers={"User-Agent": "impactverse-famine-m2/1.0"})
    with urllib.request.urlopen(req2, timeout=90) as r2:
        raw = r2.read().decode("utf-8-sig", "ignore")
    keep = ["date_start", "adm_1", "adm_2", "best", "deaths_civilians", "type_of_violence", "year"]
    df = pd.read_csv(io.StringIO(raw), usecols=lambda c: c in keep, low_memory=False)
    # HDX HXL CSVs often have a second header row starting with '#'
    df["best"] = pd.to_numeric(df["best"], errors="coerce")
    df["deaths_civilians"] = pd.to_numeric(df.get("deaths_civilians", 0), errors="coerce").fillna(0.0)
    df["dt"] = pd.to_datetime(df["date_start"], errors="coerce")
    df = df.dropna(subset=["dt", "best"]).copy()
    df = df[df["dt"] >= "2012-01-01"].copy()
    df["country_code"] = cc
    df["adm1_norm"] = df["adm_1"].astype(str).map(norm_admin) if "adm_1" in df.columns else ""
    df.to_parquet(out_p, index=False)
    return df


def backfill_sahel_prices(cc: str) -> pd.DataFrame:
    out_p = RAW_DIR / f"prices_alltype_{cc}.parquet"
    if out_p.exists():
        return pd.read_parquet(out_p)
    url = f"https://fdw.fews.net/api/marketpricefacts/?format=csv&country_code={cc}&start_date=2013-01-01&fields=simple"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "impactverse-famine-m2/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read().decode("utf-8-sig", "ignore")
        keep = ["country", "admin_1", "admin_2", "market", "product", "period_date", "value"]
        df = pd.read_csv(io.StringIO(raw), usecols=lambda c: c in keep, low_memory=False)
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna(subset=["period_date", "value", "product"]).copy()
        df = df[df["value"] > 0].copy()
        df = df[df["product"].astype(str).str.contains(STAPLE_PAT, case=False, regex=True, na=False)].copy()
        df["country_code"] = cc
        df.to_parquet(out_p, index=False)
        return df
    except Exception as e:
        print(f"  WARN Sahel prices {cc}: {e}")
        return pd.DataFrame()


def build_price_tables(pr: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return strictly causal (country-month, admin1-month) staple food inflation tables."""
    pr = pr.copy()
    pr["dt"] = pd.to_datetime(pr["period_date"], errors="coerce")
    pr = pr.dropna(subset=["dt", "value"])
    pr["ym"] = pr["dt"].dt.to_period("M").dt.to_timestamp()
    pr["adm1_norm"] = pr["admin_1"].astype(str).map(norm_admin) if "admin_1" in pr.columns else ""

    g = pr.groupby(["country_code", "adm1_norm", "market", "product", "ym"], as_index=False)["value"].median()
    g = g.sort_values(["country_code", "adm1_norm", "market", "product", "ym"]).reset_index(drop=True)
    g["log_p"] = np.log(g["value"].clip(lower=1e-3))

    chunks = []
    for (cc, a1, mkt, prod), sub in g.groupby(["country_code", "adm1_norm", "market", "product"], sort=False):
        if len(sub) < 12:
            continue
        sub = sub.set_index("ym").sort_index()
        full_idx = pd.date_range(sub.index.min(), sub.index.max(), freq="MS")
        lp = sub["log_p"].reindex(full_idx).ffill(limit=2)
        yoy = (lp - lp.shift(12)).clip(-1.5, 2.5)
        m3 = (lp - lp.shift(3)).clip(-1.0, 1.5)
        mu24 = lp.shift(1).rolling(24, min_periods=10).mean()
        sd24 = lp.shift(1).rolling(24, min_periods=10).std().clip(lower=0.05)
        z24 = ((lp - mu24) / sd24).clip(-4.0, 5.0)
        res = pd.DataFrame({
            "country_code": cc, "adm1_norm": a1, "ym": full_idx,
            "yoy": yoy.to_numpy(), "m3": m3.to_numpy(), "z24": z24.to_numpy(),
        }).dropna(subset=["yoy"])
        chunks.append(res)

    ser = pd.concat(chunks, ignore_index=True)
    cty = ser.groupby(["country_code", "ym"], as_index=False).agg(
        price_yoy_med=("yoy", "median"),
        price_yoy_p75=("yoy", lambda x: float(np.nanpercentile(x, 75))),
        price_3m_med=("m3", "median"),
        price_z24_med=("z24", "median"),
    )
    adm1 = ser[ser["adm1_norm"] != ""].groupby(["country_code", "adm1_norm", "ym"], as_index=False).agg(
        adm1_price_yoy=("yoy", "median"),
        adm1_price_3m=("m3", "median"),
    )
    return cty, adm1


def build_conflict_daily(ucdp: pd.DataFrame) -> tuple[dict[str, tuple], dict[tuple[str, str], tuple]]:
    """Pre-index sorted daily event arrays for fast O(log N) strictly causal <= T window sums."""
    cty_idx = {}
    adm1_idx = {}
    ucdp = ucdp.sort_values("dt")
    for cc, g in ucdp.groupby("country_code", sort=False):
        dts = g["dt"].to_numpy(dtype="datetime64[D]")
        deaths = g["best"].to_numpy(dtype=np.float64)
        civ = g["deaths_civilians"].to_numpy(dtype=np.float64)
        cty_idx[cc] = (dts, np.cumsum(deaths), np.cumsum(civ))
        for a1, ga in g[g["adm1_norm"] != ""].groupby("adm1_norm", sort=False):
            ad = ga["dt"].to_numpy(dtype="datetime64[D]")
            ade = ga["best"].to_numpy(dtype=np.float64)
            acv = ga["deaths_civilians"].to_numpy(dtype=np.float64)
            adm1_idx[(cc, a1)] = (ad, np.cumsum(ade), np.cumsum(acv))
    return cty_idx, adm1_idx


def query_conflict_window(entry: tuple | None, t_day: np.datetime64, days_back: int) -> tuple[float, float, float]:
    """Return (n_events, total_deaths, civ_deaths) strictly in (t_day - days_back, t_day]."""
    if entry is None:
        return 0.0, 0.0, 0.0
    dts, cs_d, cs_c = entry
    hi = int(np.searchsorted(dts, t_day, side="right"))
    lo = int(np.searchsorted(dts, t_day - np.timedelta64(days_back, "D"), side="right"))
    if hi <= lo:
        return 0.0, 0.0, 0.0
    ev = float(hi - lo)
    d_sum = float(cs_d[hi - 1] - (cs_d[lo - 1] if lo > 0 else 0.0))
    c_sum = float(cs_c[hi - 1] - (cs_c[lo - 1] if lo > 0 else 0.0))
    return ev, d_sum, c_sum


def main() -> None:
    t0 = time.time()

    # 1. Download UCDP conflict CSVs across 9 conflict countries + backfill Sahel prices (ML, BF, NE)
    ucdp_dfs = []
    sahel_pr = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        f_u = {ex.submit(fetch_ucdp_country, cc, sl): cc for cc, sl in UCDP_SLUGS.items()}
        f_p = {ex.submit(backfill_sahel_prices, cc): cc for cc in ("ML", "BF", "NE")}
        for fut in as_completed(f_u):
            cc = f_u[fut]
            df = fut.result()
            ucdp_dfs.append(df)
            print(f"  UCDP {cc}: {len(df):,} conflict events | deaths={int(df['best'].sum()):,} | range={df['dt'].min().date()}..{df['dt'].max().date()}")
        for fut in as_completed(f_p):
            cc = f_p[fut]
            dfp = fut.result()
            if len(dfp):
                sahel_pr.append(dfp)
                print(f"  Sahel prices {cc}: {len(dfp):,} rows")

    ucdp_all = pd.concat(ucdp_dfs, ignore_index=True)
    print(f"Total UCDP conflict events (2012+): {len(ucdp_all):,} ({int(ucdp_all['best'].sum()):,} fatalities) in {time.time()-t0:.1f}s")

    # 2. Combine all staple prices (existing 7 + backfilled Sahel 3)
    pr_base = pd.read_parquet(RAW_DIR / "fews_prices_10countries.parquet")
    pr_all = pd.concat([pr_base, *sahel_pr], ignore_index=True) if sahel_pr else pr_base
    cty_pr, adm1_pr = build_price_tables(pr_all)
    print(f"Price tables built: country-months={len(cty_pr):,}, admin1-months={len(adm1_pr):,}")

    # 3. Extract fnid -> admin_1 mapping from FEWS IPC raw metadata
    ipc_raw = pd.read_parquet(RAW_DIR / "fews_ipc_10countries.parquet", columns=["country_code", "fnid", "geographic_unit_name", "geographic_unit_full_name"])
    fnid_meta = ipc_raw.drop_duplicates("fnid").copy()

    def extract_adm1(row) -> str:
        full = str(row["geographic_unit_full_name"] or "")
        parts = [p.strip() for p in full.split(",") if p.strip()]
        # Typical format: "District, Admin1, Country" -> parts[-2] is Admin1; if 2 parts -> parts[0]
        if len(parts) >= 3:
            return norm_admin(parts[-2])
        if len(parts) == 2:
            return norm_admin(parts[0])
        return norm_admin(str(row["geographic_unit_name"] or ""))

    fnid_meta["adm1_norm"] = fnid_meta.apply(extract_adm1, axis=1)
    fnid_to_adm1 = dict(zip(fnid_meta["fnid"].astype(str), fnid_meta["adm1_norm"]))

    # 4. Load M1 dataset & sequences, enrich with UCDP conflict + updated country/admin1 prices!
    df = pd.read_parquet(RAW_DIR / "famine_ipc_dataset.parquet")
    seq_m1 = np.load(RAW_DIR / "famine_sequences.npz")["X_seq"]
    df["adm1_norm"] = df["fnid"].astype(str).map(fnid_to_adm1).fillna("")
    df["rep_dt"] = pd.to_datetime(df["rep_date"])

    # Refresh country-level prices (now including Sahel ML/BF/NE!) + attach subnational admin1 prices
    df = df.drop(columns=["price_yoy_med", "price_yoy_p75", "price_3m_med", "price_z24_med"])
    df["_orig_idx"] = np.arange(len(df))
    cty_pr = cty_pr.sort_values("ym")
    adm1_pr = adm1_pr.sort_values("ym")

    merged_cc = []
    for cc, g in df.groupby("country_code", sort=False):
        g = g.sort_values("rep_dt")
        pc = cty_pr[cty_pr["country_code"] == cc].drop(columns=["country_code"]).sort_values("ym")
        if len(pc):
            g = pd.merge_asof(g, pc, left_on="rep_dt", right_on="ym", direction="backward", tolerance=pd.Timedelta(days=95)).drop(columns=["ym"])
        else:
            for col in ("price_yoy_med", "price_yoy_p75", "price_3m_med", "price_z24_med"):
                g[col] = np.nan

        # Subnational admin1 prices
        pa_cc = adm1_pr[adm1_pr["country_code"] == cc]
        adm1_yoy = np.full(len(g), np.nan, dtype=np.float64)
        adm1_m3 = np.full(len(g), np.nan, dtype=np.float64)
        if len(pa_cc):
            pa_by_a1 = {a1: ga.sort_values("ym") for a1, ga in pa_cc.groupby("adm1_norm", sort=False)}
            g_reset = g.reset_index(drop=True)
            for a1, idxs in g_reset.groupby("adm1_norm").groups.items():
                if a1 in pa_by_a1:
                    sub_g = g_reset.loc[idxs, ["rep_dt"]].sort_values("rep_dt")
                    mm = pd.merge_asof(sub_g, pa_by_a1[a1][["ym", "adm1_price_yoy", "adm1_price_3m"]], left_on="rep_dt", right_on="ym", direction="backward", tolerance=pd.Timedelta(days=95))
                    adm1_yoy[sub_g.index.to_numpy()] = mm["adm1_price_yoy"].to_numpy()
                    adm1_m3[sub_g.index.to_numpy()] = mm["adm1_price_3m"].to_numpy()
        g["adm1_price_yoy"] = adm1_yoy
        g["adm1_price_3m"] = adm1_m3
        merged_cc.append(g)

    df = pd.concat(merged_cc, ignore_index=True).sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)

    # 5. Compute strictly causal <= T UCDP conflict features (country + admin1 + 90d surge!)
    cty_conf, adm1_conf = build_conflict_daily(ucdp_all)
    n = len(df)
    cty_ev90 = np.zeros(n, dtype=np.float64)
    cty_d90 = np.zeros(n, dtype=np.float64)
    cty_d180 = np.zeros(n, dtype=np.float64)
    cty_civ90 = np.zeros(n, dtype=np.float64)
    cty_surge = np.zeros(n, dtype=np.float64)
    a1_ev90 = np.zeros(n, dtype=np.float64)
    a1_d90 = np.zeros(n, dtype=np.float64)
    a1_d180 = np.zeros(n, dtype=np.float64)
    a1_civ90 = np.zeros(n, dtype=np.float64)

    ccs = df["country_code"].to_numpy()
    a1s = df["adm1_norm"].to_numpy()
    days = df["rep_dt"].to_numpy(dtype="datetime64[D]")

    for i in range(n):
        cc, a1, td = str(ccs[i]), str(a1s[i]), days[i]
        e90, d90, c90 = query_conflict_window(cty_conf.get(cc), td, 90)
        _, d180, _ = query_conflict_window(cty_conf.get(cc), td, 180)
        cty_ev90[i] = math.log1p(e90)
        cty_d90[i] = math.log1p(d90)
        cty_d180[i] = math.log1p(d180)
        cty_civ90[i] = math.log1p(c90)
        cty_surge[i] = math.log1p(d90) - math.log1p(max(0.0, d180 - d90))

        ae90, ad90, ac90 = query_conflict_window(adm1_conf.get((cc, a1)), td, 90)
        _, ad180, _ = query_conflict_window(adm1_conf.get((cc, a1)), td, 180)
        a1_ev90[i] = math.log1p(ae90)
        a1_d90[i] = math.log1p(ad90)
        a1_d180[i] = math.log1p(ad180)
        a1_civ90[i] = math.log1p(ac90)

    df["cty_conf_ev90_log"] = cty_ev90
    df["cty_conf_d90_log"] = cty_d90
    df["cty_conf_d180_log"] = cty_d180
    df["cty_civ_d90_log"] = cty_civ90
    df["cty_conf_surge"] = cty_surge
    df["adm1_conf_ev90_log"] = a1_ev90
    df["adm1_conf_d90_log"] = a1_d90
    df["adm1_conf_d180_log"] = a1_d180
    df["adm1_civ_d90_log"] = a1_civ90
    df = df.drop(columns=["rep_dt"])

    # 6. Build upgraded 6 x 15 sequence tensor (reusing M1's 10 dynamic channels + adding 4 conflict/adm1-price channels + mask_valid last)
    # Map (fnid, rep_date) -> new 4 channels so every historical sequence step gets its exact historical conflict/price!
    df["eff_price_yoy"] = df["adm1_price_yoy"].fillna(df["price_yoy_med"]).fillna(0.0)
    seq_m2 = np.zeros((n, SEQ_LEN, 15), dtype=np.float32)
    seq_m2[:, :, :10] = seq_m1[:, :, :10]
    seq_m2[:, :, 14] = seq_m1[:, :, 10]  # mask_valid stays last channel!

    # Fill channels 10..13 cleanly across each fnid's chronological rows (aligned with M1's 6-step window)
    for fnid, idxs in df.groupby("fnid", sort=False).groups.items():
        idx_arr = np.asarray(idxs)
        sub_a1d = a1_d90[idx_arr] / 6.0
        sub_ctd = cty_d90[idx_arr] / 8.0
        sub_a1e = a1_ev90[idx_arr] / 5.0
        sub_pr = df["eff_price_yoy"].to_numpy()[idx_arr]
        for pos, row_i in enumerate(idx_arr):
            for s_pos in range(SEQ_LEN):
                k = pos - (SEQ_LEN - 1 - s_pos)
                if k >= 0 and seq_m2[row_i, s_pos, 14] > 0.5:
                    seq_m2[row_i, s_pos, 10] = float(sub_a1d[k])
                    seq_m2[row_i, s_pos, 11] = float(sub_ctd[k])
                    seq_m2[row_i, s_pos, 12] = float(sub_a1e[k])
                    seq_m2[row_i, s_pos, 13] = float(sub_pr[k])

    df.to_parquet(RAW_DIR / "famine_ipc_m2.parquet", index=False)
    np.savez_compressed(RAW_DIR / "famine_sequences_m2.npz", X_seq=seq_m2)

    print(f"\nBuilt Famine M2 dataset in {time.time()-t0:.1f}s | shape={df.shape} | seq={seq_m2.shape}")
    print(f"  Country price coverage: {df['price_yoy_med'].notna().mean()*100:.1f}% | Admin1 price coverage: {df['adm1_price_yoy'].notna().mean()*100:.1f}%")
    print(f"  Country conflict (>0 deaths 90d): {(df['cty_conf_d90_log']>0).mean()*100:.1f}% | Admin1 conflict (>0 deaths 90d): {(df['adm1_conf_d90_log']>0).mean()*100:.1f}%")
    print("  Per-country Admin1 conflict match rate (>0 deaths in 180d):")
    print(df.groupby("country_code")["adm1_conf_d180_log"].apply(lambda s: round(float((s > 0).mean() * 100), 1)).to_dict())


if __name__ == "__main__":
    main()
