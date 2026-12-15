# Famine & Acute Food-Insecurity Early Warning Audit (FEWS NET `2014-2026`)

Strictly out-of-sample evaluation of **FEWS NET's official human-expert famine projections** against realised `IPC 3+` (Crisis / Emergency / Famine) and `IPC 4+` (Emergency tail risk) outcomes across **10 African crisis countries (`2014-2026`, `79,482` subnational district-periods, `6,254` districts)**, paired with a causal spatiotemporal Human + AI early-warning ensemble and an audit of **train/serve data-staleness failure modes** and **OCHA FTS humanitarian aid flows**.

Companion repo to [`charity-ce-uncertainty`](https://github.com/peteowen1/charity-ce-uncertainty), [`givewell-lookback-audit`](https://github.com/peteowen1/givewell-lookback-audit), and [`eyesight-cea-australia`](https://github.com/peteowen1/eyesight-cea-australia).

> **How to read the metrics:** **IPC 3+** = Integrated Food Security Phase Classification Crisis or worse (4-month lead); **IPC 4+** = Emergency or Famine; **PR-AUC** = Precision-Recall area (best metric for rare crisis onsets; higher = better); **LogLoss** = probabilistic calibration error (lower = better).

---

## Key Verified Findings

### 1. Frozen Temporal OOS (`2023-2026`) & Zero-Shot Sahel (`Leave-Sahel-Out`)
Trained strictly on `target_year <= 2022` (`56,657` district-periods) using keyless public **FEWS NET IPC** (`600,050` rows), **local retail staple food prices** (`107,636` rows), and **NASA POWER drought/heat anomalies** (`54,480` rows), then evaluated frozen on `2023-2026` (`N = 20,114`, `6,160` `IPC 3+`) and zero-shot on 4 completely held-out Sahel countries (`ML`, `BF`, `NE`, `TD`, `N = 12,747`):

| Task & Split | Model | LogLoss | Brier | ROC-AUC | PR-AUC | Lift vs FEWS NET Human |
|---|---|---:|---:|---:|---:|---|
| **All Districts (`2023-2026`, `N=20,114`)** | FEWS NET Official Human | 0.2820 | 0.0855 | 0.9394 | 0.8232 | baseline |
| | Pure Data-Driven Hybrid (No Human) | 0.3004 | 0.0943 | 0.9364 | 0.8264 | — |
| | **Human + AI Blend (`FEWS + Hybrid`)** | **0.2646** | **0.0800** | **0.9605** | **0.9076** | **`-0.0174` (`t = -13.12, p < 10^-38`)** |
| **New Crisis Onsets (`IPC < 3 -> 3+`, `N=14,130`)** | FEWS NET Official Human | 0.1987 | 0.0581 | 0.8716 | 0.4421 | Misses **`64.9%`** of new crises (`35.1%` recall) |
| | Pure Data-Driven Hybrid (No Human) | 0.2140 | 0.0651 | **0.9023** | 0.4086 | Beats human ROC-AUC with zero human input |
| | **Human + AI Blend (`FEWS + Hybrid`)** | **0.1902** | **0.0565** | **0.9332** | **0.6308** | **`+43%` PR-AUC (`t = -6.31`); `83.0%` recall in top 20%** |
| **Zero-Shot Sahel Onsets (`N=11,877`)** | FEWS NET Official Human | 0.1050 | 0.0264 | 0.8740 | 0.2059 | Flags `1.0%` -> `20.6%` recall |
| | **Human + AI Blend (Zero Sahel Train)** | **0.1029** | **0.0250** | **0.9308** | **0.4265** | **`+107%` PR-AUC (more than doubles FEWS Human)** |

![Famine early warning out-of-sample audit](analysis/famine-early-warning/output/01_famine_early_warning_audit.png)

### 2. Country-Level Blind Spots & Real-Time vs Stale-Feed Deployment Audit (Milestone 2)
Added `16,579` georeferenced **UCDP GED v25.1** armed-conflict events (`422,097` fatalities), subnational `admin_1` retail food-price inflation (`14,420` province-months), and a 3-layer PyTorch `FamineTransformer`:
- **Severe country-level recall gaps (`2023-2026`):** FEWS NET caught **`0.0%`** of new district food crises in **Niger (`0/58`)**, **`0.8%`** in **Somalia (`1/126`)**, **`6.2%`** in **Mali (`1/16`)**, and **`9.8%`** in **Malawi (`5/51`)**. Pure AI alone beat FEWS NET Human LogLoss in **5 of 10 countries** (`NE`, `SS`, `BF`, `ML`, `MW`); Human + AI beat FEWS NET in **9/10 countries on ROC-AUC** and **8/10 on LogLoss**.
- **Train/serve data-staleness lesson:** When conflict data is populated end-to-end (Zero-Shot Sahel `2014-2024`), adding UCDP conflict delivers an overwhelming lift (**`t = -6.97`**, **`t = -7.35`** on new onsets). On `2023-2026` temporal OOS — where annual UCDP v25.1 ends `2024-12-31` and is properly masked to `NaN` in `2025-2026` for strict train/serve parity — stale conflict slightly degrades GBDT (`+0.0044`, `t = 5.43`). **Deployment takeaway:** High-leverage risk features degrade live accuracy unless wired to a live monthly feed (e.g., UCDP Candidate / ACLED).

![FEWS NET 10-country bias and onset recall audit](analysis/famine-early-warning/output/02_fews_country_bias_audit.png)

### 3. `IPC 4+` Emergency Tail Risk & OCHA FTS Humanitarian Aid Flows
- **`IPC 4+` Emergency Tail Risk (`N = 22,825`, `809` Emergencies; `21,986` non-IPC4 districts with `400` new escalations):** FEWS NET caught only **`14.2%`** of new `IPC 4+` escalations (including **`0/214`** in Ethiopia and **`0/6`** in Mali). Human + AI raised new-escalation PR-AUC from `0.1188` to **`0.1958`** (**`+64.8%`**) and top-10% recall from `40.8%` to **`49.8%`**.
- **OCHA FTS Aid Flows (`2023 -> 2025`):** Total humanitarian aid across the 10 crisis countries fell **`-41.4%`** (`$6.86B` -> `$4.02B`; Ethiopia `-58.6%`, Somalia `-59.8%`, Kenya `-58.3%`), with strong cross-country correlation between aid volume and FEWS NET averted/over-warned emergencies (`r = 0.804`) as well as unwarned emergencies (`r = 0.812`).

![IPC 4+ emergency tail risk audit](analysis/famine-early-warning/output/03_ipc4_emergency_tail_risk_b2.png)

![OCHA FTS humanitarian aid vs FEWS NET emergencies](analysis/famine-early-warning/output/04_ocha_fts_aid_vs_fews_w24.png)

---

## Reproducing Locally

```bash
# Run automated metric verification & chart regeneration tests
python -m pytest tests/ -v

# Full end-to-end data fetch & GPU training pipeline (all keyless public APIs)
python analysis/famine-early-warning/01_fetch_fews_data.py
python analysis/famine-early-warning/02_build_dataset.py
python analysis/famine-early-warning/03_train_eval_colab.py
python analysis/famine-early-warning/04_make_charts.py
python analysis/famine-early-warning/05_fetch_conflict_and_build_m2.py
python analysis/famine-early-warning/06_train_transformer_m2_colab.py
python analysis/famine-early-warning/07_make_m2_chart.py
```

## License

MIT (see [`LICENSE`](LICENSE)). Underlying FEWS NET, NASA POWER, UCDP GED v25.1, and OCHA FTS datasets remain subject to their respective open licences.
