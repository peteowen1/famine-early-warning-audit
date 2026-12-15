# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "pyarrow", "scikit-learn", "torch"]
# ///
"""Idea #53 Milestone 2 Step 2: Train Spatiotemporal FamineTransformer + M2 GBDT (with UCDP Conflict + Admin1 Prices)
and produce a complete Country-by-Country FEWS NET Human Forecast Audit (2023-2026 Frozen OOS + Zero-Shot Sahel).
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

warnings.filterwarnings("ignore", category=UserWarning)

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    HAS_LGB = False

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

M1_COLS = [
    "lead_days", "sin_mo", "cos_mo",
    "ipc_cur", "ipc_lag1", "ipc_lag2", "ipc_delta_1",
    "ipc_max_24m", "ipc_mean_24m", "streak_ipc3",
    "cty_ipc3_share", "cty_ipc_mean",
    "price_yoy_med", "price_yoy_p75", "price_3m_med", "price_z24_med",
    "rain_90d_z", "rain_180d_z", "temp_90d_anom",
]

M2_ADD_COLS = [
    "adm1_price_yoy", "adm1_price_3m",
    "cty_conf_ev90_log", "cty_conf_d90_log", "cty_conf_d180_log", "cty_civ_d90_log", "cty_conf_surge",
    "adm1_conf_ev90_log", "adm1_conf_d90_log", "adm1_conf_d180_log", "adm1_civ_d90_log",
]

M2_COLS = M1_COLS + M2_ADD_COLS


def resolve_data_dir() -> Path:
    for c in [Path.cwd(), Path("/content"), Path(__file__).resolve().parents[2] / "data-raw" / "famine-early-warning"]:
        if (c / "famine_ipc_m2.parquet").exists() and (c / "famine_sequences_m2.npz").exists():
            return c
    raise FileNotFoundError("Could not locate M2 famine dataset")


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def fit_platt(p_oof: np.ndarray, y_oof: np.ndarray) -> tuple[float, float]:
    cal = LogisticRegression(C=2.0).fit(safe_logit(p_oof).reshape(-1, 1), y_oof)
    return float(cal.coef_[0, 0]), float(cal.intercept_[0])


def apply_platt(p: np.ndarray, a: float, b: float) -> np.ndarray:
    return expit(a * safe_logit(p) + b)


def fit_two_way_blend(p_a_oof: np.ndarray, p_b_oof: np.ndarray, y_oof: np.ndarray) -> tuple[float, float]:
    za, zb = safe_logit(p_a_oof), safe_logit(p_b_oof)

    def loss_fn(params):
        w = float(expit(params[0]))
        b = params[1]
        p = np.clip(expit(w * za + (1.0 - w) * zb + b), 1e-6, 1.0 - 1e-6)
        return -np.mean(y_oof * np.log(p) + (1.0 - y_oof) * np.log(1.0 - p)) + 0.002 * (b ** 2)

    res = minimize(loss_fn, np.array([0.0, 0.0]), method="BFGS")
    return float(expit(res.x[0])), float(res.x[1])


class FamineTransformer(nn.Module):
    """3-layer Pre-Norm Temporal Transformer with learnable step positional embeddings + attention pooling."""

    def __init__(self, seq_dim: int = 15, d_model: int = 128, nhead: int = 4, num_layers: int = 3, seq_len: int = 6):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(seq_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=0.20, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.attn = nn.Sequential(nn.Linear(d_model, 32), nn.Tanh(), nn.Linear(32, 1))
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        mask = seq[:, :, -1] > 0.5  # True = valid
        x = self.in_proj(seq) + self.pos_emb[:, : seq.shape[1], :]
        h = self.encoder(x, src_key_padding_mask=~mask)
        scores = self.attn(h).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(scores, dim=1).unsqueeze(-1)
        attn_pool = torch.sum(h * w, dim=1)
        last_step = h[:, -1, :]
        return self.head(torch.cat([attn_pool, last_step], dim=1)).squeeze(-1)


def make_year_folds(years: np.ndarray, n_folds: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    uniq = np.sort(np.unique(years))
    chunks = np.array_split(uniq, n_folds)
    return [(~np.isin(years, ch), np.isin(years, ch)) for ch in chunks]


def train_transformer_cv(
    seqs_pool: np.ndarray, y_pool: np.ndarray, years_pool: np.ndarray, seqs_te: np.ndarray,
    epochs: int = 30, batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    folds = make_year_folds(years_pool, n_folds=4)
    oof_raw = np.zeros(len(y_pool), dtype=np.float64)
    te_all = []

    for fi, (tr_m, va_m) in enumerate(folds):
        ytr, yva = y_pool[tr_m], y_pool[va_m]
        str_, sva = seqs_pool[tr_m], seqs_pool[va_m]
        f_va, f_te = [], []
        for s_off in (101, 202):
            torch.manual_seed(SEED + fi * 31 + s_off)
            model = FamineTransformer(seq_dim=str_.shape[-1], d_model=128, nhead=4, num_layers=3, seq_len=str_.shape[1]).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=3e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            loss_fn = nn.BCEWithLogitsLoss()

            ds = torch.utils.data.TensorDataset(torch.from_numpy(str_), torch.from_numpy(ytr.astype(np.float32)))
            dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)
            sv_t = torch.from_numpy(sva).to(DEVICE)
            best_ll, best_st = 1e9, None

            for ep in range(epochs):
                model.train()
                for sb, yb in dl:
                    sb, yb = sb.to(DEVICE), yb.to(DEVICE)
                    opt.zero_grad()
                    loss = loss_fn(model(sb), yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                if ep >= 5:
                    model.eval()
                    with torch.no_grad():
                        vp = torch.sigmoid(model(sv_t)).cpu().numpy()
                        vll = float(log_loss(yva, np.clip(vp, 1e-6, 1 - 1e-6)))
                        if vll < best_ll:
                            best_ll = vll
                            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if best_st is not None:
                model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(sv_t)).cpu().numpy()
                # Batch test inference cleanly
                tps = []
                for b0 in range(0, len(seqs_te), 2048):
                    tps.append(torch.sigmoid(model(torch.from_numpy(seqs_te[b0: b0 + 2048]).to(DEVICE))).cpu().numpy())
                tp = np.concatenate(tps, axis=0)
            f_va.append(vp)
            f_te.append(tp)

        oof_raw[va_m] = np.mean(f_va, axis=0)
        te_all.append(np.mean(f_te, axis=0))

    te_raw = np.mean(te_all, axis=0)
    a, b = fit_platt(oof_raw, y_pool)
    return apply_platt(oof_raw, a, b), apply_platt(te_raw, a, b)


def fit_gbdt_cv(X_pool: np.ndarray, y_pool: np.ndarray, years_pool: np.ndarray, X_te: np.ndarray):
    folds = make_year_folds(years_pool, n_folds=4)

    def run_one(fn):
        oof = np.zeros(len(y_pool), dtype=np.float64)
        tes = []
        for tr_m, va_m in folds:
            m = fn()
            m.fit(X_pool[tr_m], y_pool[tr_m])
            oof[va_m] = m.predict_proba(X_pool[va_m])[:, 1]
            tes.append(m.predict_proba(X_te)[:, 1])
        te_r = np.mean(tes, axis=0)
        a, b = fit_platt(oof, y_pool)
        return apply_platt(oof, a, b), apply_platt(te_r, a, b)

    oofs, tes = [], []
    o1, t1 = run_one(lambda: HistGradientBoostingClassifier(max_depth=4, learning_rate=0.04, max_iter=240, min_samples_leaf=30, l2_regularization=3.0, random_state=SEED))
    oofs.append(o1); tes.append(t1)
    if HAS_XGB:
        o2, t2 = run_one(lambda: xgb.XGBClassifier(n_estimators=260, max_depth=4, learning_rate=0.035, subsample=0.8, colsample_bytree=0.8, min_child_weight=15, reg_lambda=4.0, eval_metric="logloss", tree_method="hist", random_state=SEED, n_jobs=4))
        oofs.append(o2); tes.append(t2)
    if HAS_LGB:
        o3, t3 = run_one(lambda: lgb.LGBMClassifier(n_estimators=240, max_depth=4, num_leaves=15, learning_rate=0.035, subsample=0.8, colsample_bytree=0.8, min_child_samples=30, reg_lambda=4.0, random_state=SEED, verbose=-1, n_jobs=4))
        oofs.append(o3); tes.append(t3)
    return np.mean(oofs, axis=0), np.mean(tes, axis=0)


def paired_ll_test(y_true: np.ndarray, p_mod: np.ndarray, p_ref: np.ndarray) -> dict:
    pm, pr = np.clip(p_mod, 1e-6, 1 - 1e-6), np.clip(p_ref, 1e-6, 1 - 1e-6)
    d = -(y_true * np.log(pm) + (1 - y_true) * np.log(1 - pm)) + (y_true * np.log(pr) + (1 - y_true) * np.log(1 - pr))
    mean_d = float(d.mean())
    se_d = float(d.std(ddof=1) / math.sqrt(len(d)))
    t_s = mean_d / se_d if se_d > 0 else 0.0
    p_v = float(math.erfc(abs(t_s) / math.sqrt(2.0)))
    return {"delta_ll": round(mean_d, 4), "se": round(se_d, 4), "t_stat": round(t_s, 2), "p_val": round(p_v, 6)}


def score_row(name: str, y_true: np.ndarray, p: np.ndarray, p_ref: np.ndarray | None = None) -> dict:
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    res = {
        "model": name,
        "n": int(len(y_true)),
        "pos": int(y_true.sum()),
        "logloss": round(float(log_loss(y_true, pc)), 4),
        "brier": round(float(brier_score_loss(y_true, pc)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, pc)), 4),
        "pr_auc": round(float(average_precision_score(y_true, pc)), 4),
    }
    if p_ref is not None:
        dm = paired_ll_test(y_true, pc, p_ref)
        res["dm_delta_ll"] = dm["delta_ll"]
        res["dm_t"] = dm["t_stat"]
        res["dm_p"] = dm["p_val"]
    return res


def run_eval(label: str, df: pd.DataFrame, seqs: np.ndarray, pool_m: np.ndarray, te_m: np.ndarray):
    has_fews = df["fews_human_proj"].notna().to_numpy()
    pool_m = pool_m & has_fews
    te_m = te_m & has_fews
    y = df["y_ipc3_next"].to_numpy(dtype=np.int64)
    yp, yt = y[pool_m], y[te_m]
    yr_p = df.loc[pool_m, "rep_year"].to_numpy()

    # 1. Persistence & FEWS NET Official Human Forecast
    p_pers = LogisticRegression(C=1.0).fit(df.loc[pool_m, ["ipc_cur"]].to_numpy(), yp).predict_proba(df.loc[te_m, ["ipc_cur"]].to_numpy())[:, 1]
    folds = make_year_folds(yr_p, n_folds=4)
    oof_fews, fews_tes = np.zeros(len(yp), dtype=np.float64), []
    Xfw_p, Xfw_t = df.loc[pool_m, ["fews_human_proj"]].to_numpy(), df.loc[te_m, ["fews_human_proj"]].to_numpy()
    for tr_m, va_m in folds:
        mf = LogisticRegression(C=1.0).fit(Xfw_p[tr_m], yp[tr_m])
        oof_fews[va_m] = mf.predict_proba(Xfw_p[va_m])[:, 1]
        fews_tes.append(mf.predict_proba(Xfw_t)[:, 1])
    p_fews = np.mean(fews_tes, axis=0)

    # 2. Ablation: M1 GBDT (NO UCDP Conflict, NO Admin1 Prices) vs M2 GBDT (+UCDP Conflict +Admin1 Prices)
    oof_m1, p_m1 = fit_gbdt_cv(df.loc[pool_m, M1_COLS].to_numpy(dtype=np.float32), yp, yr_p, df.loc[te_m, M1_COLS].to_numpy(dtype=np.float32))
    oof_m2, p_m2 = fit_gbdt_cv(df.loc[pool_m, M2_COLS].to_numpy(dtype=np.float32), yp, yr_p, df.loc[te_m, M2_COLS].to_numpy(dtype=np.float32))

    # 3. M2 PyTorch FamineTransformer (3-layer Pre-Norm Transformer over 6x15 conflict+price+climate sequence)
    oof_tr, p_tr = train_transformer_cv(seqs[pool_m], yp, yr_p, seqs[te_m])

    # 4. Pure Data-Driven M2 Hybrid (FamineTransformer + M2 GBDT — ZERO human inputs!)
    w_tr, b_dd = fit_two_way_blend(oof_tr, oof_m2, yp)
    oof_dd = expit(w_tr * safe_logit(oof_tr) + (1.0 - w_tr) * safe_logit(oof_m2) + b_dd)
    p_dd = expit(w_tr * safe_logit(p_tr) + (1.0 - w_tr) * safe_logit(p_m2) + b_dd)

    # 5. M2 Human + AI Blend (FEWS NET + M2 Hybrid)
    w_ai, b_ha = fit_two_way_blend(oof_dd, oof_fews, yp)
    p_ha = expit(w_ai * safe_logit(p_dd) + (1.0 - w_ai) * safe_logit(p_fews) + b_ha)

    onset_m = df.loc[te_m, "ipc_cur"].to_numpy() < 3.0

    def tbl(mask, sub):
        ys = yt[mask]
        rows = [
            score_row("Persistence (IPC_cur)", ys, p_pers[mask]),
            score_row("FEWS NET Official Human Forecast", ys, p_fews[mask], p_ref=p_pers[mask]),
            score_row("M1 GBDT (No Conflict)", ys, p_m1[mask], p_ref=p_fews[mask]),
            score_row("M2 GBDT (+UCDP Conflict +Adm1 Price)", ys, p_m2[mask], p_ref=p_m1[mask]),
            score_row("M2 PyTorch FamineTransformer (6x15)", ys, p_tr[mask], p_ref=p_fews[mask]),
            score_row("M2 Pure AI Hybrid (No Human)", ys, p_dd[mask], p_ref=p_fews[mask]),
            score_row("M2 Human + AI Blend (FEWS + M2)", ys, p_ha[mask], p_ref=p_fews[mask]),
        ]
        rdf = pd.DataFrame(rows)
        dm_conf = paired_ll_test(ys, p_m2[mask], p_m1[mask])
        dm_ha = paired_ll_test(ys, p_ha[mask], p_fews[mask])
        print(f"\n=== {label} — {sub} (N={mask.sum():,}, pos={ys.sum():,} [{ys.mean()*100:.1f}%]) ===")
        print(f"w_tr={w_tr:.3f}, w_ai={w_ai:.3f} | UCDP Conflict+Adm1 Lift: {dm_conf['delta_ll']:+.4f} (t={dm_conf['t_stat']}, p={dm_conf['p_val']}) | M2 Human+AI vs FEWS: {dm_ha['delta_ll']:+.4f} (t={dm_ha['t_stat']}, p={dm_ha['p_val']})")
        print(rdf.to_string(index=False))
        return rdf, {"w_tr": round(w_tr, 4), "w_ai": round(w_ai, 4), "dm_conflict_lift": dm_conf, "dm_ha_vs_fews": dm_ha}

    r_all, m_all = tbl(np.ones(len(yt), dtype=bool), "ALL DISTRICTS")
    r_on, m_on = tbl(onset_m, "NEW CRISIS ONSET (IPC < 3 -> 3+)")
    return r_all, m_all, r_on, m_on, {"pers": p_pers, "fews": p_fews, "m1": p_m1, "m2": p_m2, "tr": p_tr, "dd": p_dd, "ha": p_ha}, te_m


def main() -> None:
    data_dir = resolve_data_dir()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Device: {DEVICE} ({gpu_name}) | Idea #53 M2 FamineTransformer + UCDP Conflict Audit")

    df = pd.read_parquet(data_dir / "famine_ipc_m2.parquet")
    seqs = np.load(data_dir / "famine_sequences_m2.npz")["X_seq"]

    # Train/serve parity guard: HDX UCDP GED v25.1 covers through 2024-12-31 -> mask 2025+ conflict to native NaN (never fake 0 peace!)
    conf_cols = [c for c in M2_ADD_COLS if "conf" in c or "civ" in c]
    post_ucdp = (df["rep_year"] >= 2025).to_numpy()
    df.loc[post_ucdp, conf_cols] = np.nan
    seqs[post_ucdp, :, 10:13] = 0.0

    pool_t = (df["target_year"] <= 2022).to_numpy()
    te_t = (df["rep_year"] >= 2023).to_numpy()
    r_all, m_all, r_on, m_on, preds_t, te_used = run_eval("FROZEN TEMPORAL OOS (2023-2026)", df, seqs, pool_t, te_t)

    # Country-by-Country FEWS NET Human Forecast Audit on 2023-2026 Frozen OOS!
    oos = df.loc[te_used, ["country_code", "country", "fnid", "district", "adm1_norm", "rep_date", "target_date", "rep_year", "ipc_cur", "price_yoy_med", "adm1_conf_d90_log", "fews_human_proj", "ipc_next", "y_ipc3_next"]].copy().reset_index(drop=True)
    for k, a in preds_t.items():
        oos[f"p_{k}"] = a

    cty_rows = []
    for (cc, cname), g in oos.groupby(["country_code", "country"]):
        y = g["y_ipc3_next"].to_numpy()
        fews_flag = (g["fews_human_proj"] >= 3.0).to_numpy()
        ll_fews = float(log_loss(y, np.clip(g["p_fews"], 1e-6, 1 - 1e-6), labels=[0, 1]))
        ll_ha = float(log_loss(y, np.clip(g["p_ha"], 1e-6, 1 - 1e-6), labels=[0, 1]))
        ll_dd = float(log_loss(y, np.clip(g["p_dd"], 1e-6, 1 - 1e-6), labels=[0, 1]))
        auc_fews = float(roc_auc_score(y, g["p_fews"])) if 0 < y.sum() < len(y) else np.nan
        auc_ha = float(roc_auc_score(y, g["p_ha"])) if 0 < y.sum() < len(y) else np.nan
        # Onset miss rate per country
        gon = g[g["ipc_cur"] < 3.0]
        on_pos = int(gon["y_ipc3_next"].sum())
        on_rec_fews = float((gon["y_ipc3_next"] & (gon["fews_human_proj"] >= 3.0)).sum() / on_pos) if on_pos > 0 else np.nan
        cty_rows.append({
            "cc": cc, "country": cname, "n": int(len(g)),
            "actual_ipc3_pct": round(float(y.mean() * 100), 1),
            "fews_flag_ipc3_pct": round(float(fews_flag.mean() * 100), 1),
            "fews_bias_pp": round(float((fews_flag.mean() - y.mean()) * 100), 1),
            "onset_n_pos": on_pos,
            "fews_onset_recall_pct": round(on_rec_fews * 100, 1) if pd.notna(on_rec_fews) else None,
            "ll_fews": round(ll_fews, 4),
            "ll_pure_ai": round(ll_dd, 4),
            "ll_human_ai": round(ll_ha, 4),
            "delta_ll_ha": round(ll_ha - ll_fews, 4),
            "auc_fews": round(auc_fews, 3) if pd.notna(auc_fews) else None,
            "auc_human_ai": round(auc_ha, 3) if pd.notna(auc_ha) else None,
        })
    cty_df = pd.DataFrame(cty_rows).sort_values("fews_bias_pp")
    print("\n=== COUNTRY-BY-COUNTRY FEWS NET HUMAN FORECAST AUDIT (2023-2026 FROZEN OOS) ===")
    print(cty_df.to_string(index=False))

    # Zero-Shot Leave-Sahel-Out
    is_sahel = df["country_code"].isin(["ML", "BF", "NE", "TD"]).to_numpy()
    r_sh_all, m_sh_all, r_sh_on, m_sh_on, _, _ = run_eval("ZERO-SHOT LEAVE-SAHEL-OUT", df, seqs, ~is_sahel, is_sahel)

    out_dir = Path("/content") if Path("/content").exists() else Path(".")
    oos.to_parquet(out_dir / "preds_famine_m2_oos.parquet", index=False)
    summary = {
        "gpu_name": gpu_name,
        "temporal_all": r_all.to_dict(orient="records"),
        "temporal_all_meta": m_all,
        "temporal_onset": r_on.to_dict(orient="records"),
        "temporal_onset_meta": m_on,
        "country_audit_2023_2026": cty_df.to_dict(orient="records"),
        "leave_sahel_all": r_sh_all.to_dict(orient="records"),
        "leave_sahel_all_meta": m_sh_all,
        "leave_sahel_onset": r_sh_on.to_dict(orient="records"),
        "leave_sahel_onset_meta": m_sh_on,
    }
    (out_dir / "results_famine_m2.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("\nWrote results_famine_m2.json and preds_famine_m2_oos.parquet cleanly.")


if __name__ == "__main__":
    main()
