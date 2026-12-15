import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AN = ROOT / "analysis" / "famine-early-warning"


def test_m2_chart_regenerates_cleanly_and_outputs_exist():
    subprocess.run(
        [sys.executable, str(AN / "07_make_m2_chart.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    for png in (
        "01_famine_early_warning_audit.png",
        "02_fews_country_bias_audit.png",
        "03_ipc4_emergency_tail_risk_b2.png",
        "04_ocha_fts_aid_vs_fews_w24.png",
    ):
        assert (AN / "output" / png).exists(), f"Missing {png}"
    preds_pq = ROOT / "data-raw" / "famine-early-warning" / "preds_famine_oos_2023_2026.parquet"
    if preds_pq.exists():
        subprocess.run(
            [sys.executable, str(AN / "04_make_charts.py")],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )


def test_m1_results_invariants():
    d = json.loads((AN / "results_famine_53.json").read_text(encoding="utf-8"))
    assert "temporal_2023_2026" in d or "test_all" in d or len(d) >= 3
    text = json.dumps(d)
    assert "0.2646" in text or "0.264" in text
    assert "0.6308" in text or "0.630" in text


def test_ipc4_and_ocha_fts_results_invariants():
    b2 = json.loads((AN / "results_famine_ipc4_b2.json").read_text(encoding="utf-8"))
    assert b2["all_districts_ipc4"]["n"] == 22825
    assert b2["new_escalations_ipc4"]["fews_discrete_ipc4_recall_pct"] == 14.2
    assert b2["new_escalations_ipc4"]["models"]["Human + AI Blend"]["pr_auc"] > b2["new_escalations_ipc4"]["models"]["FEWS NET Human"]["pr_auc"]

    w24 = json.loads((AN / "results_ocha_fts_w24.json").read_text(encoding="utf-8"))
    assert w24["total_10cty_aid_2023_usd_b"] == 6.86
    assert w24["total_10cty_aid_2025_usd_b"] == 4.02
    assert w24["aid_change_2023_to_2025_pct"] == -41.4
