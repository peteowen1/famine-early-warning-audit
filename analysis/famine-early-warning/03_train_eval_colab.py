# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "pyarrow", "scikit-learn", "torch"]
# ///
"""Idea #53 Step 3: Train & rigorously evaluate Famine Early Warning (IPC 3+ at ~4-month lead time) on Colab GPU.

Strict zero-leakage temporal protocol:
  - Train pool: target_year <= 2022 (4-fold contiguous year-block OOF inside <=2022)
  - Frozen OOS test: rep_year >= 2023 (ZERO overlap between train targets and test inputs!)

Benchmarks evaluated on BOTH (A) All Subnational Districts and (B) Critical New-Crisis Onset (IPC_cur < 3 -> IPC 3+):
  1. Persistence (ipc_cur alone)
  2. FEWS NET Official Human Forecast (published AT date T — direct audit of human experts!)
  3. GBDT (IPC History Only — Ablation without food prices & climate)
  4. GBDT Ensemble (IPC + Local Market Staple Food Prices + NASA POWER Climate — ZERO human projections!)
  5. PyTorch FamineWarningNet (Conv1D + BiGRU + Attention over 6-step sequence)
  6. Pure Data-Driven Hybrid (FamineWarningNet + GBDT Ensemble — ZERO human projections!)
  7. Human + AI Blend (FEWS NET Official Forecast + Data-Driven Hybrid — tests independent early-warning alpha!)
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

IPC_ONLY_COLS = [
    "lead_days", "sin_mo", "cos_mo",
    "ipc_cur", "ipc_lag1", "ipc_lag2", "ipc_delta_1",
    "ipc_max_24m", "ipc_mean_24m", "streak_ipc3",
    "cty_ipc3_share", "cty_ipc_mean",
]

EXT_SIGNAL_COLS = [
    "price_yoy_med", "price_yoy_p75", "price_3m_med", "price_z24_med",
    "rain_90d_z", "rain_180d_z", "temp_90d_anom",
]

FULL_COLS = IPC_ONLY_COLS + EXT_SIGNAL_COLS


def resolve_data_dir() -> Path:
    for c in [Path.cwd(), Path("/content"), Path(__file__).resolve().parents[2] / "data-raw" / "famine-early-warning"]:
        if (c / "famine_ipc_dataset.parquet").exists() and (c / "famine_sequences.npz").exists():
            return c
    raise FileNotFoundError("Could not locate famine_ipc_dataset.parquet")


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


class FamineWarningNet(nn.Module):
    """Temporal Conv1D + BiGRU + Attention over subnational IPC, food-price & drought history."""

    def __init__(self, seq_dim: int = 11, hidden: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(seq_dim, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Sequential(nn.Linear(hidden * 2, 32), nn.Tanh(), nn.Linear(32, 1))
        self.head = nn.Sequential(
            nn.Linear(hidden * 4, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        mask = seq[:, :, -1] > 0.5
        x = self.stem(seq.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(x)
        scores = self.attn(h).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(scores, dim=1).unsqueeze(-1)
        attn_pool = torch.sum(h * w, dim=1)
        last_step = h[:, -1, :]
        return self.head(torch.cat([attn_pool, last_step], dim=1)).squeeze(-1)


def make_year_folds(years: np.ndarray, n_folds: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    uniq = np.sort(np.unique(years))
    chunks = np.array_split(uniq, n_folds)
    return [(~np.isin(years, ch), np.isin(years, ch)) for ch in chunks]


def train_nn_cv(
    seqs_pool: np.ndarray, y_pool: np.ndarray, years_pool: np.ndarray, seqs_te: np.ndarray,
    epochs: int = 28, batch_size: int = 512,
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
            model = FamineWarningNet(seq_dim=str_.shape[-1], hidden=64).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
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
                tp = torch.sigmoid(model(torch.from_numpy(seqs_te).to(DEVICE))).cpu().numpy()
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
    o1, t1 = run_one(lambda: HistGradientBoostingClassifier(max_depth=4, learning_rate=0.04, max_iter=220, min_samples_leaf=30, l2_regularization=3.0, random_state=SEED))
    oofs.append(o1); tes.append(t1)
    if HAS_XGB:
        o2, t2 = run_one(lambda: xgb.XGBClassifier(n_estimators=240, max_depth=4, learning_rate=0.035, subsample=0.8, colsample_bytree=0.8, min_child_weight=15, reg_lambda=4.0, eval_metric="logloss", tree_method="hist", random_state=SEED, n_jobs=4))
        oofs.append(o2); tes.append(t2)
    if HAS_LGB:
        o3, t3 = run_one(lambda: lgb.LGBMClassifier(n_estimators=220, max_depth=4, num_leaves=15, learning_rate=0.035, subsample=0.8, colsample_bytree=0.8, min_child_samples=30, reg_lambda=4.0, random_state=SEED, verbose=-1, n_jobs=4))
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
    cal = LogisticRegression(C=1e6).fit(safe_logit(pc).reshape(-1, 1), y_true)
    order = np.argsort(pc)
    bins = np.array_split(order, 5)
    ece = sum((len(idx) / len(y_true)) * abs(float(pc[idx].mean()) - float(y_true[idx].mean())) for idx in bins)
    res = {
        "model": name,
        "n": int(len(y_true)),
        "pos": int(y_true.sum()),
        "logloss": round(float(log_loss(y_true, pc)), 4),
        "brier": round(float(brier_score_loss(y_true, pc)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, pc)), 4),
        "pr_auc": round(float(average_precision_score(y_true, pc)), 4),
        "cal_slope": round(float(cal.coef_[0, 0]), 3),
        "ece_5bin": round(float(ece), 4),
    }
    if p_ref is not None:
        dm = paired_ll_test(y_true, pc, p_ref)
        res["dm_delta_ll"] = dm["delta_ll"]
        res["dm_t"] = dm["t_stat"]
        res["dm_p"] = dm["p_val"]
    # Recall at top-20% alert budget (for onset subset) and at p>=0.5
    thr20 = float(np.quantile(pc, 0.80))
    res["recall_top20"] = round(float(y_true[pc >= thr20].sum() / max(1, y_true.sum())), 4)
    return res


def run_eval(label: str, df: pd.DataFrame, seqs: np.ndarray, pool_m: np.ndarray, te_m: np.ndarray):
    # Restrict cleanly to rows where FEWS NET official human forecast exists so every comparison is 100% apples-to-apples!
    has_fews = df["fews_human_proj"].notna().to_numpy()
    pool_m = pool_m & has_fews
    te_m = te_m & has_fews

    y = df["y_ipc3_next"].to_numpy(dtype=np.int64)
    yp, yt = y[pool_m], y[te_m]
    yr_p = df.loc[pool_m, "rep_year"].to_numpy()

    # 1. Persistence baseline (ipc_cur calibrated on train pool)
    m_pers = LogisticRegression(C=1.0).fit(df.loc[pool_m, ["ipc_cur"]].to_numpy(), yp)
    p_pers = m_pers.predict_proba(df.loc[te_m, ["ipc_cur"]].to_numpy())[:, 1]

    # 2. FEWS NET Official Human Forecast (calibrated strictly on train pool so its discrete 1..5 phase maps fairly to probs!)
    folds = make_year_folds(yr_p, n_folds=4)
    oof_fews = np.zeros(len(yp), dtype=np.float64)
    fews_tes = []
    X_fw_p = df.loc[pool_m, ["fews_human_proj", "ipc_cur"]].to_numpy()
    X_fw_t = df.loc[te_m, ["fews_human_proj", "ipc_cur"]].to_numpy()
    # Pure FEWS NET projection alone (1-var)
    oof_fews1 = np.zeros(len(yp), dtype=np.float64)
    fews1_tes = []
    for tr_m, va_m in folds:
        mf1 = LogisticRegression(C=1.0).fit(X_fw_p[tr_m, :1], yp[tr_m])
        oof_fews1[va_m] = mf1.predict_proba(X_fw_p[va_m, :1])[:, 1]
        fews1_tes.append(mf1.predict_proba(X_fw_t[:, :1])[:, 1])
    p_fews = np.mean(fews1_tes, axis=0)

    # 3. GBDT (IPC History Only — Ablation without market prices & climate)
    oof_gb_ipc, p_gb_ipc = fit_gbdt_cv(
        df.loc[pool_m, IPC_ONLY_COLS].to_numpy(dtype=np.float32), yp, yr_p,
        df.loc[te_m, IPC_ONLY_COLS].to_numpy(dtype=np.float32),
    )

    # 4. GBDT Ensemble (IPC + Market Prices + NASA Climate — ZERO human projections!)
    oof_gb_full, p_gb_full = fit_gbdt_cv(
        df.loc[pool_m, FULL_COLS].to_numpy(dtype=np.float32), yp, yr_p,
        df.loc[te_m, FULL_COLS].to_numpy(dtype=np.float32),
    )

    # 5. PyTorch FamineWarningNet (6x11 temporal sequence — ZERO human projections!)
    oof_nn, p_nn = train_nn_cv(seqs[pool_m], yp, yr_p, seqs[te_m])

    # 6. Pure Data-Driven Hybrid (FamineWarningNet + Full GBDT — ZERO human projections!)
    w_nn, b_dd = fit_two_way_blend(oof_nn, oof_gb_full, yp)
    oof_dd = expit(w_nn * safe_logit(oof_nn) + (1.0 - w_nn) * safe_logit(oof_gb_full) + b_dd)
    p_dd = expit(w_nn * safe_logit(p_nn) + (1.0 - w_nn) * safe_logit(p_gb_full) + b_dd)

    # 7. Human + AI Blend (FEWS NET Official Forecast + Pure Data-Driven Hybrid, weights fit ONLY on <=2022 OOF!)
    w_ai, b_ha = fit_two_way_blend(oof_dd, oof_fews1, yp)
    p_ha = expit(w_ai * safe_logit(p_dd) + (1.0 - w_ai) * safe_logit(p_fews) + b_ha)

    # Evaluate on (A) ALL districts and (B) Critical New-Crisis Onset subset (ipc_cur < 3)
    te_ipc_cur = df.loc[te_m, "ipc_cur"].to_numpy()
    onset_m = te_ipc_cur < 3.0

    def build_table(mask, sub_lbl):
        ys = yt[mask]
        rows = [
            score_row("Persistence (IPC_cur only)", ys, p_pers[mask]),
            score_row("FEWS NET Official Human Forecast", ys, p_fews[mask], p_ref=p_pers[mask]),
            score_row("GBDT (IPC History Only)", ys, p_gb_ipc[mask], p_ref=p_pers[mask]),
            score_row("GBDT (+Food Prices +Climate)", ys, p_gb_full[mask], p_ref=p_pers[mask]),
            score_row("PyTorch FamineWarningNet (6x11)", ys, p_nn[mask], p_ref=p_pers[mask]),
            score_row("Data-Driven Hybrid (No Human)", ys, p_dd[mask], p_ref=p_fews[mask]),
            score_row("Human + AI Blend (FEWS + Hybrid)", ys, p_ha[mask], p_ref=p_fews[mask]),
        ]
        rdf = pd.DataFrame(rows)
        dm_ext = paired_ll_test(ys, p_gb_full[mask], p_gb_ipc[mask])
        dm_ha_vs_fews = paired_ll_test(ys, p_ha[mask], p_fews[mask])
        dm_dd_vs_fews = paired_ll_test(ys, p_dd[mask], p_fews[mask])
        print(f"\n=== {label} — {sub_lbl} (N={mask.sum():,}, pos={ys.sum():,} [{ys.mean()*100:.1f}%]) ===")
        print(f"Weights: w_nn={w_nn:.3f} | Human+AI w_ai={w_ai:.3f} | Prices+Climate Lift: {dm_ext['delta_ll']:+.4f} (t={dm_ext['t_stat']}, p={dm_ext['p_val']})")
        print(f"Data-Driven vs FEWS Human: {dm_dd_vs_fews['delta_ll']:+.4f} (t={dm_dd_vs_fews['t_stat']}, p={dm_dd_vs_fews['p_val']}) | Human+AI vs FEWS Human: {dm_ha_vs_fews['delta_ll']:+.4f} (t={dm_ha_vs_fews['t_stat']}, p={dm_ha_vs_fews['p_val']})")
        print(rdf[["model", "logloss", "brier", "roc_auc", "pr_auc", "cal_slope", "ece_5bin", "recall_top20"]].to_string(index=False))
        return rdf, {"w_nn": round(w_nn, 4), "w_ai": round(w_ai, 4), "dm_prices_climate_lift": dm_ext, "dm_dd_vs_fews": dm_dd_vs_fews, "dm_ha_vs_fews": dm_ha_vs_fews}

    all_m = np.ones(len(yt), dtype=bool)
    r_all, m_all = build_table(all_m, "ALL DISTRICTS")
    r_on, m_on = build_table(onset_m, "NEW CRISIS ONSET (IPC_cur < 3 -> IPC 3+)")

    # Direct FEWS NET binary audit (when FEWS NET projects Phase 3+ vs Phase 1-2)
    fews_raw = df.loc[te_m, "fews_human_proj"].to_numpy()
    fews_bin = fews_raw >= 3.0
    on_fews_recall = float(yt[onset_m & fews_bin].sum() / max(1, yt[onset_m].sum()))
    on_fews_prec = float(yt[onset_m & fews_bin].mean()) if (onset_m & fews_bin).any() else 0.0
    on_fews_flag_rate = float(fews_bin[onset_m].mean())
    # Compare AI matched to the EXACT same alert rate as FEWS NET on the New Crisis Onset subset!
    thr_match = float(np.quantile(p_ha[onset_m], 1.0 - on_fews_flag_rate)) if on_fews_flag_rate > 0 else 1.0
    ha_on_recall_matched = float(yt[onset_m & (p_ha >= thr_match)].sum() / max(1, yt[onset_m].sum()))
    dd_thr_match = float(np.quantile(p_dd[onset_m], 1.0 - on_fews_flag_rate)) if on_fews_flag_rate > 0 else 1.0
    dd_on_recall_matched = float(yt[onset_m & (p_dd >= dd_thr_match)].sum() / max(1, yt[onset_m].sum()))
    audit_onset = {
        "onset_n": int(onset_m.sum()),
        "onset_true_transitions": int(yt[onset_m].sum()),
        "fews_alert_rate": round(on_fews_flag_rate, 4),
        "fews_human_recall": round(on_fews_recall, 4),
        "fews_human_precision": round(on_fews_prec, 4),
        "data_driven_recall_at_fews_rate": round(dd_on_recall_matched, 4),
        "human_plus_ai_recall_at_fews_rate": round(ha_on_recall_matched, 4),
    }
    print(f"\nNEW-CRISIS ONSET AUDIT at FEWS NET's exact alert rate ({on_fews_flag_rate*100:.1f}%): FEWS Human Recall={on_fews_recall*100:.1f}% | Pure AI Recall={dd_on_recall_matched*100:.1f}% | Human+AI Recall={ha_on_recall_matched*100:.1f}%")

    preds = {
        "pers": p_pers, "fews": p_fews, "gb_ipc": p_gb_ipc,
        "gb_full": p_gb_full, "nn": p_nn, "dd": p_dd, "ha": p_ha,
    }
    return r_all, m_all, r_on, m_on, audit_onset, preds, te_m


def main() -> None:
    data_dir = resolve_data_dir()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Device: {DEVICE} ({gpu_name}) | Idea #53 Famine Early Warning (IPC 3+)")

    df = pd.read_parquet(data_dir / "famine_ipc_dataset.parquet")
    seqs = np.load(data_dir / "famine_sequences.npz")["X_seq"]

    # Split 1: Strict Frozen Temporal OOS (train target_year <= 2022, test rep_year >= 2023)
    pool_t = (df["target_year"] <= 2022).to_numpy()
    te_t = (df["rep_year"] >= 2023).to_numpy()
    r_all, m_all, r_on, m_on, aud_on, preds_t, te_used = run_eval("FROZEN TEMPORAL OOS (2023-2026)", df, seqs, pool_t, te_t)

    # Split 2: Zero-Shot Leave-Sahel-Out (train on East + Southern Africa, test ALL Sahel ML/BF/NE/TD!)
    is_sahel = df["country_code"].isin(["ML", "BF", "NE", "TD"]).to_numpy()
    r_sh_all, m_sh_all, r_sh_on, m_sh_on, aud_sh, _, _ = run_eval("ZERO-SHOT LEAVE-SAHEL-OUT", df, seqs, ~is_sahel, is_sahel)

    # Export OOS 2023-2026 predictions for editorial charts
    out_dir = Path("/content") if Path("/content").exists() else Path(".")
    oos = df.loc[te_used, ["country_code", "country", "fnid", "district", "rep_date", "target_date", "rep_year", "ipc_cur", "price_yoy_med", "rain_90d_z", "fews_human_proj", "ipc_next", "y_ipc3_next"]].copy().reset_index(drop=True)
    for k, a in preds_t.items():
        oos[f"p_{k}"] = a
    oos.to_parquet(out_dir / "preds_famine_oos_2023_2026.parquet", index=False)

    summary = {
        "gpu_name": gpu_name,
        "temporal_all": r_all.to_dict(orient="records"),
        "temporal_all_meta": m_all,
        "temporal_onset": r_on.to_dict(orient="records"),
        "temporal_onset_meta": m_on,
        "temporal_onset_fews_audit": aud_on,
        "leave_sahel_all": r_sh_all.to_dict(orient="records"),
        "leave_sahel_all_meta": m_sh_all,
        "leave_sahel_onset": r_sh_on.to_dict(orient="records"),
        "leave_sahel_onset_meta": m_sh_on,
        "leave_sahel_onset_fews_audit": aud_sh,
    }
    (out_dir / "results_famine_53.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {out_dir / 'results_famine_53.json'} and preds_famine_oos_2023_2026.parquet cleanly.")


if __name__ == "__main__":
    main()
