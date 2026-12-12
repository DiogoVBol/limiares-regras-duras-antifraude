"""Ranqueia todos os 3.000 trios da REGRA TESTE (Online) por Saldo = Volume VP - (Volume FP + Volume FN) e gera relatório HTML."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from jinja2 import Template
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.discover_rules import (  # noqa: E402
    REPORTS_DIR,
    base_layout,
    fmt_fptp,
    fmt_int,
    fmt_money,
    fmt_pct,
)
from src.optimize_regra_teste import (  # noqa: E402
    ONLINE_PARQUET,
    T1_VALUES,
    T2_VALUES,
    T3_VALUES,
    format_trio,
)

OUT_JSON = REPORTS_DIR / "top10_trios_saldo_online.json"
OUT_HTML = REPORTS_DIR / "top10_trios_regra_teste.html"


def _sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def scan_3000_trios_split(
    mcc_arr: np.ndarray,
    tx_arr: np.ndarray,
    amt_arr: np.ndarray,
    y_arr: np.ndarray,
    mcc_counts_by_t1: dict[str, int],
) -> pd.DataFrame:
    """Avalia os 3.000 trios (15 x 10 x 20) com matriz completa e Saldo = VP$ - (FP$ + FN$)."""
    n = int(len(y_arr))
    n_pos = int(y_arr.sum())
    n_neg = int(n - n_pos)
    tot_fraud_usd = float(amt_arr[y_arr == 1].sum())
    tot_legit_usd = float(amt_arr[y_arr == 0].sum())

    rows: list[dict[str, Any]] = []
    for t1 in T1_VALUES:
        m1 = mcc_arr >= t1
        n_mccs = mcc_counts_by_t1[f"{t1:.4f}"]
        for t2 in T2_VALUES:
            m12 = m1 & (tx_arr >= t2)
            a_sub = amt_arr[m12]
            y_sub = y_arr[m12]
            for t3 in T3_VALUES:
                h = a_sub >= t3
                yh = y_sub[h]
                ah = a_sub[h]

                vp = int(yh.sum())
                fp = int(len(yh) - vp)
                fn = int(n_pos - vp)
                vn = int(n_neg - fp)

                vp_usd = float(ah[yh == 1].sum()) if vp > 0 else 0.0
                fp_usd = float(ah[yh == 0].sum()) if fp > 0 else 0.0
                fn_usd = tot_fraud_usd - vp_usd
                vn_usd = tot_legit_usd - fp_usd
                saldo_usd = vp_usd - (fp_usd + fn_usd)

                fpr_pct = (fp / n_neg * 100.0) if n_neg > 0 else 0.0
                fnr_pct = (fn / n_pos * 100.0) if n_pos > 0 else 0.0
                fp_vp_ratio = (fp / vp) if vp > 0 else None

                rows.append(
                    {
                        "t1": float(t1),
                        "t2": int(t2),
                        "t3": int(t3),
                        "n_mccs": n_mccs,
                        "is_strict_3d": bool(t1 > 0.0 and t2 >= 1 and t3 > 0),
                        "vp": vp,
                        "fn": fn,
                        "fp": fp,
                        "vn": vn,
                        "fpr_pct": round(fpr_pct, 4),
                        "fnr_pct": round(fnr_pct, 2),
                        "fp_vp_ratio": round(fp_vp_ratio, 2) if fp_vp_ratio is not None else None,
                        "vp_usd": round(vp_usd, 2),
                        "fn_usd": round(fn_usd, 2),
                        "fp_usd": round(fp_usd, 2),
                        "vn_usd": round(vn_usd, 2),
                        "saldo_usd": round(saldo_usd, 2),
                    }
                )
    return pd.DataFrame(rows)


def compute_all_top10() -> dict[str, Any]:
    t0 = time.perf_counter()
    con = duckdb.connect()
    try:
        df = con.execute(
            f"""
            SELECT split, is_fraud, mcc, tx_count_24h, amount
            FROM read_parquet('{_sql_path(ONLINE_PARQUET)}')
            """
        ).fetchdf()
    finally:
        con.close()

    tr = df[df["split"] == "train"].copy()
    va = df[df["split"] == "val"].copy()
    te = df[df["split"] == "test"].copy()

    base_rate = float(tr["is_fraud"].mean())
    mcc_agg = tr.groupby("mcc")["is_fraud"].agg(["count", "sum"])
    mcc_rates_series = (mcc_agg["sum"] + 500.0 * base_rate) / (mcc_agg["count"] + 500.0)
    mcc_map = mcc_rates_series.to_dict()
    mcc_counts_by_t1 = {f"{t1:.4f}": int((mcc_rates_series >= t1).sum()) for t1 in T1_VALUES}

    for sub in (va, te):
        sub["mcc_rate"] = sub["mcc"].map(mcc_map).fillna(base_rate).to_numpy(dtype=np.float64)

    val_df = scan_3000_trios_split(
        va["mcc_rate"].to_numpy(),
        va["tx_count_24h"].to_numpy(),
        va["amount"].to_numpy(),
        va["is_fraud"].to_numpy(dtype=np.int8),
        mcc_counts_by_t1,
    )
    test_df = scan_3000_trios_split(
        te["mcc_rate"].to_numpy(),
        te["tx_count_24h"].to_numpy(),
        te["amount"].to_numpy(),
        te["is_fraud"].to_numpy(dtype=np.int8),
        mcc_counts_by_t1,
    )
    assert len(val_df) == 3000 and len(test_df) == 3000

    merged = val_df.merge(
        test_df,
        on=["t1", "t2", "t3", "n_mccs", "is_strict_3d"],
        suffixes=("_val", "_test"),
    )

    def extract_top10(sub_df: pd.DataFrame) -> list[dict[str, Any]]:
        ordered = sub_df.sort_values(
            ["saldo_usd_val", "fp_usd_val", "fpr_pct_val"],
            ascending=[False, True, True],
        ).head(10).reset_index(drop=True)

        items: list[dict[str, Any]] = []
        for idx, r in ordered.iterrows():
            rank = int(idx + 1)
            t1, t2, t3 = float(r["t1"]), int(r["t2"]), int(r["t3"])

            def pack(suffix: str) -> dict[str, Any]:
                fptp_raw = r[f"fp_vp_ratio_{suffix}"]
                return {
                    "vp": int(r[f"vp_{suffix}"]),
                    "fn": int(r[f"fn_{suffix}"]),
                    "fp": int(r[f"fp_{suffix}"]),
                    "vn": int(r[f"vn_{suffix}"]),
                    "fpr_pct": float(r[f"fpr_pct_{suffix}"]),
                    "fnr_pct": float(r[f"fnr_pct_{suffix}"]),
                    "fp_vp_ratio": None if pd.isna(fptp_raw) else float(fptp_raw),
                    "vp_usd": float(r[f"vp_usd_{suffix}"]),
                    "fn_usd": float(r[f"fn_usd_{suffix}"]),
                    "fp_usd": float(r[f"fp_usd_{suffix}"]),
                    "vn_usd": float(r[f"vn_usd_{suffix}"]),
                    "saldo_usd": float(r[f"saldo_usd_{suffix}"]),
                }

            items.append(
                {
                    "rank": rank,
                    "t1": t1,
                    "t2": t2,
                    "t3": t3,
                    "n_mccs": int(r["n_mccs"]),
                    "expr": format_trio(t1, t2, t3),
                    "short_label": f"#{rank} ({t1:.4f} | ≥{t2} | ≥${t3})",
                    "val": pack("val"),
                    "test": pack("test"),
                }
            )
        return items

    top10_all = extract_top10(merged)
    top10_3d = extract_top10(merged[merged["is_strict_3d"]])

    payload = {
        "total_trios": int(len(merged)),
        "split_stats": {
            "val_n": int(len(va)),
            "val_frauds": int(va["is_fraud"].sum()),
            "val_fraud_usd": round(float(va.loc[va["is_fraud"] == 1, "amount"].sum()), 2),
            "test_n": int(len(te)),
            "test_frauds": int(te["is_fraud"].sum()),
            "test_fraud_usd": round(float(te.loc[te["is_fraud"] == 1, "amount"].sum()), 2),
        },
        "top10_all": top10_all,
        "top10_strict3d": top10_3d,
    }
    print(f"[ok] Varredura completa dos 3.000 trios concluída em {time.perf_counter() - t0:.1f}s")
    return payload


def build_tab_charts(tab_key: str, top10: list[dict[str, Any]]) -> dict[str, str]:
    rev = list(reversed(top10))
    y_lbls = [p["short_label"] for p in rev]

    fin_vals_val = [p["val"][k] for p in rev for k in ("saldo_usd", "vp_usd", "fp_usd", "fn_usd")]
    fin_vals_test = [p["test"][k] for p in rev for k in ("saldo_usd", "vp_usd", "fp_usd", "fn_usd")]

    fig_fin = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=("Validação (2015) — Volumes & Saldo (US$)", "Teste Out-of-Time (2016) — Volumes & Saldo (US$)"),
        horizontal_spacing=0.08,
    )
    series_fin = [
        ("saldo_usd", "Saldo = VP − (FP + FN)", "#059669"),
        ("vp_usd", "Volume VP (Fraude Evitada)", "#2563eb"),
        ("fp_usd", "Volume FP (Legítima Bloqueada)", "#f59e0b"),
        ("fn_usd", "Volume FN (Fraude Perdida)", "#dc2626"),
    ]
    for col_idx, sk in [(1, "val"), (2, "test")]:
        for mkey, mlabel, mcolor in series_fin:
            vals = [p[sk][mkey] for p in rev]
            fig_fin.add_trace(
                go.Bar(
                    name=mlabel,
                    y=y_lbls,
                    x=vals,
                    orientation="h",
                    marker_color=mcolor,
                    text=[fmt_money(v) for v in vals],
                    textposition="outside",
                    cliponaxis=False,
                    legendgroup=mkey,
                    showlegend=(col_idx == 1),
                    hovertemplate=f"%{{y}}<br>{mlabel}: %{{text}}<extra></extra>",
                ),
                row=1,
                col=col_idx,
            )
    fig_fin.update_layout(
        **base_layout(640, {"l": 235, "r": 65, "t": 85, "b": 42}),
        barmode="group",
        legend={"orientation": "h", "y": 1.11, "x": 0.5, "xanchor": "center"},
    )
    fig_fin.update_xaxes(range=[min(0.0, min(fin_vals_val) * 1.45), max(1.0, max(fin_vals_val) * 1.32)], row=1, col=1)
    fig_fin.update_xaxes(range=[min(0.0, min(fin_vals_test) * 1.45), max(1.0, max(fin_vals_test) * 1.32)], row=1, col=2)

    cnt_vals_val = [p["val"][k] for p in rev for k in ("vp", "fn", "fp")]
    cnt_vals_test = [p["test"][k] for p in rev for k in ("vp", "fn", "fp")]

    fig_cnt = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=("Validação (2015) — Qtd. VP, FN e FP", "Teste Out-of-Time (2016) — Qtd. VP, FN e FP"),
        horizontal_spacing=0.08,
    )
    series_cnt = [
        ("vp", "VP (Fraude Bloqueada)", "#059669"),
        ("fn", "FN (Fraude Perdida)", "#dc2626"),
        ("fp", "FP (Legítima Bloqueada)", "#f59e0b"),
    ]
    for col_idx, sk in [(1, "val"), (2, "test")]:
        for mkey, mlabel, mcolor in series_cnt:
            vals = [p[sk][mkey] for p in rev]
            hovers = [
                (
                    f"<b>{p['short_label']}</b><br>"
                    f"VP: {fmt_int(p[sk]['vp'])} ({fmt_money(p[sk]['vp_usd'])})<br>"
                    f"FN: {fmt_int(p[sk]['fn'])} ({fmt_money(p[sk]['fn_usd'])}) · FNR {p[sk]['fnr_pct']:.2f}%<br>"
                    f"FP: {fmt_int(p[sk]['fp'])} ({fmt_money(p[sk]['fp_usd'])}) · FPR {p[sk]['fpr_pct']:.3f}%<br>"
                    f"VN: {fmt_int(p[sk]['vn'])} ({fmt_money(p[sk]['vn_usd'])})<br>"
                    f"Saldo: {fmt_money(p[sk]['saldo_usd'])}"
                )
                for p in rev
            ]
            fig_cnt.add_trace(
                go.Bar(
                    name=mlabel,
                    y=y_lbls,
                    x=vals,
                    orientation="h",
                    marker_color=mcolor,
                    text=[fmt_int(v) for v in vals],
                    textposition="outside",
                    cliponaxis=False,
                    legendgroup=mkey,
                    showlegend=(col_idx == 1),
                    hovertext=hovers,
                    hoverinfo="text",
                ),
                row=1,
                col=col_idx,
            )
    fig_cnt.update_layout(
        **base_layout(580, {"l": 235, "r": 50, "t": 85, "b": 42}),
        barmode="group",
        legend={"orientation": "h", "y": 1.11, "x": 0.5, "xanchor": "center"},
    )
    fig_cnt.update_xaxes(range=[0, max(cnt_vals_val + [1]) * 1.28], row=1, col=1)
    fig_cnt.update_xaxes(range=[0, max(cnt_vals_test + [1]) * 1.28], row=1, col=2)

    return {
        "finance": pio.to_html(
            fig_fin,
            include_plotlyjs=False,
            full_html=False,
            div_id=f"chart_{tab_key}_finance",
            config={"responsive": True, "displaylogo": False},
        ),
        "matrix_counts": pio.to_html(
            fig_cnt,
            include_plotlyjs=False,
            full_html=False,
            div_id=f"chart_{tab_key}_matrix_counts",
            config={"responsive": True, "displaylogo": False},
        ),
    }


def format_table_rows(top10: list[dict[str, Any]], split_key: str) -> list[dict[str, Any]]:
    rows = []
    for p in top10:
        m = p[split_key]
        rows.append(
            {
                "rank": p["rank"],
                "trio": f"({p['t1']:.4f}, ≥ {p['t2']}, ≥ US$ {p['t3']})",
                "n_mccs": p["n_mccs"],
                "vp": fmt_int(m["vp"]),
                "fn": fmt_int(m["fn"]),
                "fp": fmt_int(m["fp"]),
                "vn": fmt_int(m["vn"]),
                "fpr": fmt_pct(m["fpr_pct"], 3),
                "fnr": fmt_pct(m["fnr_pct"], 2),
                "fptp": fmt_fptp(m["fp_vp_ratio"]),
                "vp_usd": fmt_money(m["vp_usd"]),
                "fn_usd": fmt_money(m["fn_usd"]),
                "fp_usd": fmt_money(m["fp_usd"]),
                "vn_usd": fmt_money(m["vn_usd"]),
                "saldo": fmt_money(m["saldo_usd"]),
                "saldo_num": m["saldo_usd"],
            }
        )
    return rows


def build_matrix_js_payload(top10: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for p in top10:
        entry: dict[str, Any] = {
            "rank": p["rank"],
            "label": p["short_label"],
            "expr": p["expr"],
            "n_mccs": p["n_mccs"],
        }
        for sk in ("val", "test"):
            m = p[sk]
            total_pos = max(int(m["vp"]) + int(m["fn"]), 1)
            total_neg = max(int(m["fp"]) + int(m["vn"]), 1)
            vp_pct = int(m["vp"]) / total_pos * 100.0
            vn_pct = int(m["vn"]) / total_neg * 100.0
            entry[sk] = {
                "vp": fmt_int(m["vp"]),
                "vp_pct": fmt_pct(vp_pct, 2),
                "vp_usd": fmt_money(m["vp_usd"]),
                "fn": fmt_int(m["fn"]),
                "fnr": fmt_pct(m["fnr_pct"], 2),
                "fn_usd": fmt_money(m["fn_usd"]),
                "fp": fmt_int(m["fp"]),
                "fpr": fmt_pct(m["fpr_pct"], 3),
                "fp_usd": fmt_money(m["fp_usd"]),
                "vn": fmt_int(m["vn"]),
                "vn_pct": fmt_pct(vn_pct, 3),
                "vn_usd": fmt_money(m["vn_usd"]),
                "saldo": fmt_money(m["saldo_usd"]),
                "saldo_pos": bool(m["saldo_usd"] >= 0),
            }
        out.append(entry)
    return out


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Top 10 Melhores Trios · REGRA TESTE (Saldo = VP − (FP + FN))</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      --bg: #f1f5f9;
      --surface: #ffffff;
      --slate-900: #0f172a;
      --slate-800: #1e293b;
      --slate-600: #475569;
      --border: #e2e8f0;
      --blue: #2563eb;
      --red: #dc2626;
      --emerald: #059669;
      --amber: #d97706;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--slate-800);
      line-height: 1.5;
    }
    header {
      background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
      color: #f8fafc;
      padding: 26px 32px 20px;
      border-bottom: 3px solid var(--blue);
    }
    .wrap { max-width: 1500px; margin: 0 auto; }
    .badge {
      display: inline-block;
      background: rgba(37, 99, 235, 0.25);
      border: 1px solid rgba(96, 165, 250, 0.45);
      color: #93c5fd;
      font-size: 12px;
      font-weight: 600;
      padding: 3px 10px;
      border-radius: 999px;
      margin-bottom: 8px;
    }
    h1 { margin: 0 0 6px; font-size: 25px; }
    .subtitle { margin: 0; color: #cbd5e1; font-size: 14px; }
    .tab-bar {
      position: sticky;
      top: 0;
      z-index: 40;
      background: rgba(255, 255, 255, 0.96);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
      padding: 12px 32px;
    }
    .tab-buttons { display: flex; gap: 10px; flex-wrap: wrap; max-width: 1500px; margin: 0 auto; }
    .tab-btn {
      border: 1px solid var(--border);
      background: #f8fafc;
      color: var(--slate-600);
      font-weight: 700;
      font-size: 14px;
      padding: 9px 18px;
      border-radius: 10px;
      cursor: pointer;
    }
    .tab-btn.active { background: var(--slate-900); color: #ffffff; border-color: var(--slate-900); }
    main { max-width: 1500px; margin: 24px auto 48px; padding: 0 24px; }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .formula-banner {
      background: #eff6ff;
      border: 1px solid #bfdbfe;
      border-left: 4px solid var(--blue);
      border-radius: 10px;
      padding: 13px 18px;
      font-size: 13px;
      color: #1e293b;
      margin-bottom: 20px;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }
    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 15px 18px;
    }
    .kpi-card.green { border-top: 3px solid var(--emerald); }
    .kpi-card.blue { border-top: 3px solid var(--blue); }
    .kpi-card.red { border-top: 3px solid var(--red); }
    .kpi-card.amber { border-top: 3px solid var(--amber); }
    .kpi-label { font-size: 11px; font-weight: 700; text-transform: uppercase; color: var(--slate-600); margin-bottom: 5px; }
    .kpi-val { font-size: 20px; font-weight: 700; color: var(--slate-900); }
    .kpi-sub { font-size: 12px; color: var(--slate-600); margin-top: 4px; }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
      margin-bottom: 20px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .card h2 { margin: 0 0 6px; font-size: 18px; color: var(--slate-900); }
    .card p.desc { margin: 0 0 14px; font-size: 13px; color: var(--slate-600); }
    .selector-row {
      display: flex;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 14px;
      background: #f8fafc;
      padding: 12px 14px;
      border-radius: 10px;
      border: 1px solid var(--border);
    }
    .selector-row label { font-weight: 700; font-size: 13px; color: var(--slate-900); }
    .selector-row select {
      padding: 7px 12px;
      border-radius: 8px;
      border: 1px solid #cbd5e1;
      font-size: 13px;
      font-weight: 600;
      background: #ffffff;
      color: var(--slate-900);
    }
    .cm-pair {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 18px;
    }
    .cm-box {
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      background: #fcfdff;
    }
    .cm-box h3 { margin: 0 0 10px; font-size: 14px; color: var(--slate-900); }
    .cm-grid {
      display: grid;
      grid-template-columns: 115px 1fr 1fr;
      gap: 8px;
      align-items: stretch;
    }
    .cm-head {
      background: #f1f5f9;
      border-radius: 8px;
      padding: 8px;
      font-size: 11.5px;
      font-weight: 700;
      text-align: center;
      color: var(--slate-600);
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .cm-cell { border-radius: 10px; padding: 12px; border: 1px solid transparent; }
    .cm-vp { background: #ecfdf5; border-color: #a7f3d0; }
    .cm-fn { background: #fef2f2; border-color: #fecaca; }
    .cm-fp { background: #fffbeb; border-color: #fde68a; }
    .cm-vn { background: #eff6ff; border-color: #bfdbfe; }
    .cm-title { font-size: 11px; font-weight: 700; text-transform: uppercase; margin-bottom: 4px; }
    .cm-num { font-size: 19px; font-weight: 800; color: var(--slate-900); }
    .cm-usd { font-size: 13px; font-weight: 700; color: #0f172a; margin-top: 2px; }
    .cm-meta { font-size: 11.5px; color: var(--slate-600); margin-top: 2px; }
    .plotly-graph-div { width: 100% !important; }
    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }
    th { background: #f8fafc; color: var(--slate-600); font-weight: 700; font-size: 11px; text-transform: uppercase; }
    th.th-group { text-align: center; font-size: 11px; letter-spacing: 0.04em; border-bottom: 2px solid var(--border); }
    th.th-rule { background: #f1f5f9; color: #334155; }
    th.th-mat { background: #ecfdf5; color: #065f46; }
    th.th-rate { background: #eff6ff; color: #1e40af; }
    th.th-fin { background: #fef3c7; color: #92400e; }
    tbody tr:nth-child(even) td { background: #fcfdff; }
    tbody tr:hover td { background: #f1f5f9; }
    code { background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 11.5px; color: #0f172a; }
    .num-pos { color: #059669; font-weight: 700; }
    .num-neg { color: #dc2626; font-weight: 700; }
  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <div class="badge">TOP 10 TRIOS DE 3.000 COMBINAÇÕES · REGRA TESTE (ONLINE TRANSACTION)</div>
      <h1>Top 10 Trios — Matriz Completa (VP, VN, FP, FN) & Saldo Financeiro</h1>
      <p class="subtitle">Regra: <code>mcc_fraud_rate_train ≥ t1 AND tx_count_24h ≥ t2 AND amount ≥ t3</code> · Varredura completa dos 3.000 trios ranqueados na Validação (2015) e testados em 2016.</p>
    </div>
  </header>

  <div class="tab-bar">
    <div class="tab-buttons">
      {% for t in tabs %}
      <button class="tab-btn {{ 'active' if loop.first else '' }}" onclick="switchTab('panel-{{ t.key }}', this)">
        {{ t.title }}
      </button>
      {% endfor %}
    </div>
  </div>

  <main>
    <div class="formula-banner">
      <strong>Critério de Ranking & Fórmula Financeira Exata:</strong>
      <code>Saldo Financeiro = Volume VP (US$) − (Volume FP (US$) + Volume FN (US$))</code>,
      onde <strong>Volume VP</strong> é o total em dólares de fraudes bloqueadas, <strong>Volume FP</strong> é o total em dólares das transações legítimas bloqueadas incorretamente e <strong>Volume FN</strong> é o total em dólares das fraudes não detectadas. O Top 10 é ordenado pelo maior <strong>Saldo Financeiro na Validação (2015)</strong>.
    </div>

    {% for t in tabs %}
    <div id="panel-{{ t.key }}" class="tab-panel {{ 'active' if loop.first else '' }}">
      <div class="kpi-grid">
        <div class="kpi-card green">
          <div class="kpi-label">#1 Melhor Trio (Validação 2015)</div>
          <div class="kpi-val {{ 'num-pos' if t.kpi.val_saldo_pos else 'num-neg' }}">{{ t.kpi.val_saldo }}</div>
          <div class="kpi-sub">{{ t.kpi.best_trio }} · {{ t.kpi.best_mccs }} MCCs · Teste 2016: {{ t.kpi.test_saldo }}</div>
        </div>
        <div class="kpi-card red">
          <div class="kpi-label">#1 Fraudes: VP vs FN (Val → Teste)</div>
          <div class="kpi-val">{{ t.kpi.val_vp }} VP / {{ t.kpi.val_fn }} FN</div>
          <div class="kpi-sub">Val: {{ t.kpi.val_vp_usd }} evitado vs {{ t.kpi.val_fn_usd }} perdido · Teste: {{ t.kpi.test_vp }} VP / {{ t.kpi.test_fn }} FN</div>
        </div>
        <div class="kpi-card amber">
          <div class="kpi-label">#1 Legítimas: VN vs FP (Val → Teste)</div>
          <div class="kpi-val">{{ t.kpi.val_vn }} VN / {{ t.kpi.val_fp }} FP</div>
          <div class="kpi-sub">Val: {{ t.kpi.val_fp_usd }} em FP (FPR {{ t.kpi.val_fpr }}) · Teste: {{ t.kpi.test_fp_usd }} (FPR {{ t.kpi.test_fpr }})</div>
        </div>
        <div class="kpi-card blue">
          <div class="kpi-label">Decomposição #1 (Teste 2016)</div>
          <div class="kpi-val">{{ t.kpi.test_vp_usd }} <span style="font-size:12px;color:#64748b">VP</span></div>
          <div class="kpi-sub">− (FP {{ t.kpi.test_fp_usd }} + FN {{ t.kpi.test_fn_usd }}) = <strong>{{ t.kpi.test_saldo }}</strong></div>
        </div>
      </div>

      <div class="card">
        <h2>1. Visualizador Interativo da Matriz de Confusão 2×2</h2>
        <p class="desc">Escolha qualquer trio de #1 a #10 para inspecionar contagens (VP, FN, FP, VN), volumes financeiros em dólar e o Saldo Financeiro na Validação (2015) e no Teste (2016).</p>
        <div class="selector-row">
          <label for="sel-{{ t.key }}">Selecionar Trio:</label>
          <select id="sel-{{ t.key }}" onchange="renderMatrix('{{ t.key }}', this.value)">
            {% for m in t.matrix_items %}
            <option value="{{ loop.index0 }}">{{ m.label }}</option>
            {% endfor %}
          </select>
          <code id="expr-{{ t.key }}"></code>
        </div>
        <div class="cm-pair" id="cm-container-{{ t.key }}"></div>
      </div>

      <div class="card">
        <h2>2. Matriz Completa & Saldo Financeiro — Validação (2015 · Critério de Ranking)</h2>
        <p class="desc">Base de seleção dos Top 10 trios ({{ t.val_total_tx }} transações | {{ t.val_total_frauds }} fraudes | {{ t.val_total_fraud_usd }} em fraudes).</p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th class="th-group th-rule" colspan="3">Definição do Trio</th>
                <th class="th-group th-mat" colspan="4">Matriz de Confusão (Qtd.)</th>
                <th class="th-group th-rate" colspan="3">Taxas</th>
                <th class="th-group th-fin" colspan="5">Volumes Financeiros & Saldo (US$)</th>
              </tr>
              <tr>
                <th>#</th>
                <th>Trio (t1, t2, t3)</th>
                <th>MCCs</th>
                <th>VP</th>
                <th>FN</th>
                <th>FP</th>
                <th>VN</th>
                <th>FPR</th>
                <th>FNR</th>
                <th>FP:VP</th>
                <th>Volume VP</th>
                <th>Volume FN</th>
                <th>Volume FP</th>
                <th>Volume VN</th>
                <th>Saldo = VP−(FP+FN)</th>
              </tr>
            </thead>
            <tbody>
              {% for r in t.val_rows %}
              <tr>
                <td><strong>#{{ r.rank }}</strong></td>
                <td><code>{{ r.trio }}</code></td>
                <td>{{ r.n_mccs }}</td>
                <td><strong>{{ r.vp }}</strong></td>
                <td>{{ r.fn }}</td>
                <td>{{ r.fp }}</td>
                <td>{{ r.vn }}</td>
                <td>{{ r.fpr }}</td>
                <td>{{ r.fnr }}</td>
                <td>{{ r.fptp }}</td>
                <td>{{ r.vp_usd }}</td>
                <td>{{ r.fn_usd }}</td>
                <td>{{ r.fp_usd }}</td>
                <td>{{ r.vn_usd }}</td>
                <td class="{{ 'num-pos' if r.saldo_num >= 0 else 'num-neg' }}">{{ r.saldo }}</td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h2>3. Matriz Completa & Saldo Financeiro — Teste Out-of-Time (2016)</h2>
        <p class="desc">Desempenho cego em 2016 ({{ t.test_total_tx }} transações | {{ t.test_total_frauds }} fraudes | {{ t.test_total_fraud_usd }} em fraudes) com os trios congelados.</p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th class="th-group th-rule" colspan="3">Definição do Trio</th>
                <th class="th-group th-mat" colspan="4">Matriz de Confusão (Qtd.)</th>
                <th class="th-group th-rate" colspan="3">Taxas</th>
                <th class="th-group th-fin" colspan="5">Volumes Financeiros & Saldo (US$)</th>
              </tr>
              <tr>
                <th>#</th>
                <th>Trio (t1, t2, t3)</th>
                <th>MCCs</th>
                <th>VP</th>
                <th>FN</th>
                <th>FP</th>
                <th>VN</th>
                <th>FPR</th>
                <th>FNR</th>
                <th>FP:VP</th>
                <th>Volume VP</th>
                <th>Volume FN</th>
                <th>Volume FP</th>
                <th>Volume VN</th>
                <th>Saldo = VP−(FP+FN)</th>
              </tr>
            </thead>
            <tbody>
              {% for r in t.test_rows %}
              <tr>
                <td><strong>#{{ r.rank }}</strong></td>
                <td><code>{{ r.trio }}</code></td>
                <td>{{ r.n_mccs }}</td>
                <td><strong>{{ r.vp }}</strong></td>
                <td>{{ r.fn }}</td>
                <td>{{ r.fp }}</td>
                <td>{{ r.vn }}</td>
                <td>{{ r.fpr }}</td>
                <td>{{ r.fnr }}</td>
                <td>{{ r.fptp }}</td>
                <td>{{ r.vp_usd }}</td>
                <td>{{ r.fn_usd }}</td>
                <td>{{ r.fp_usd }}</td>
                <td>{{ r.vn_usd }}</td>
                <td class="{{ 'num-pos' if r.saldo_num >= 0 else 'num-neg' }}">{{ r.saldo }}</td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h2>4. Comparativo de Volumes Financeiros & Saldo dos Top 10 Trios</h2>
        <p class="desc">Saldo = Volume VP − (Volume FP + Volume FN) comparado aos três componentes em dólar.</p>
        {{ t.charts.finance | safe }}
      </div>

      <div class="card">
        <h2>5. Comparativo de Contagens da Matriz: VP, FN e FP</h2>
        <p class="desc">Quantidade de acertos (VP), fraudes perdidas (FN) e falsos alarmes (FP) na Validação e no Teste.</p>
        {{ t.charts.matrix_counts | safe }}
      </div>
    </div>
    {% endfor %}
  </main>

  <script>
    const MATRIX_DATA = {{ matrix_json | safe }};

    function buildMatrixCard(title, m) {
      const saldoClass = m.saldo_pos ? 'num-pos' : 'num-neg';
      return `
        <div class="cm-box">
          <h3>${title} · Saldo = <span class="${saldoClass}">${m.saldo}</span></h3>
          <div class="cm-grid">
            <div class="cm-head">Real \\ Previsto</div>
            <div class="cm-head">Bloqueia (Alerta)</div>
            <div class="cm-head">Aprova</div>

            <div class="cm-head">Fraude (1)</div>
            <div class="cm-cell cm-vp">
              <div class="cm-title">VP · Verdadeiro Positivo</div>
              <div class="cm-num">${m.vp}</div>
              <div class="cm-usd">${m.vp_usd}</div>
              <div class="cm-meta">${m.vp_pct} das fraudes</div>
            </div>
            <div class="cm-cell cm-fn">
              <div class="cm-title">FN · Falso Negativo</div>
              <div class="cm-num">${m.fn}</div>
              <div class="cm-usd">${m.fn_usd}</div>
              <div class="cm-meta">FNR ${m.fnr}</div>
            </div>

            <div class="cm-head">Legítima (0)</div>
            <div class="cm-cell cm-fp">
              <div class="cm-title">FP · Falso Positivo</div>
              <div class="cm-num">${m.fp}</div>
              <div class="cm-usd">${m.fp_usd}</div>
              <div class="cm-meta">FPR ${m.fpr}</div>
            </div>
            <div class="cm-cell cm-vn">
              <div class="cm-title">VN · Verdadeiro Negativo</div>
              <div class="cm-num">${m.vn}</div>
              <div class="cm-usd">${m.vn_usd}</div>
              <div class="cm-meta">${m.vn_pct} aprovadas</div>
            </div>
          </div>
        </div>
      `;
    }

    function renderMatrix(tabKey, idx) {
      const item = MATRIX_DATA[tabKey][Number(idx)];
      document.getElementById('expr-' + tabKey).textContent = item.expr + ' (' + item.n_mccs + ' MCCs)';
      document.getElementById('cm-container-' + tabKey).innerHTML =
        buildMatrixCard('Validação (2015)', item.val) +
        buildMatrixCard('Teste Out-of-Time (2016)', item.test);
    }

    function switchTab(panelId, btn) {
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      const panel = document.getElementById(panelId);
      panel.classList.add('active');
      btn.classList.add('active');
      requestAnimationFrame(() => {
        panel.querySelectorAll('.plotly-graph-div').forEach(gd => {
          if (window.Plotly && window.Plotly.Plots) {
            window.Plotly.Plots.resize(gd);
          }
        });
        window.dispatchEvent(new Event('resize'));
      });
    }

    Object.keys(MATRIX_DATA).forEach(k => renderMatrix(k, 0));
  </script>
</body>
</html>
"""


def render_html(data: dict[str, Any]) -> None:
    ss = data["split_stats"]
    tabs = []
    matrix_payload: dict[str, Any] = {}

    for key, title, items in [
        ("all3000", "Top 10 · Todos os 3.000 Trios (por Saldo)", data["top10_all"]),
        ("strict3d", "Top 10 · Estritamente 3D (t1>0, t2≥1, t3>0)", data["top10_strict3d"]),
    ]:
        b = items[0]
        bv, bt = b["val"], b["test"]
        tabs.append(
            {
                "key": key,
                "title": title,
                "val_total_tx": fmt_int(ss["val_n"]),
                "val_total_frauds": fmt_int(ss["val_frauds"]),
                "val_total_fraud_usd": fmt_money(ss["val_fraud_usd"]),
                "test_total_tx": fmt_int(ss["test_n"]),
                "test_total_frauds": fmt_int(ss["test_frauds"]),
                "test_total_fraud_usd": fmt_money(ss["test_fraud_usd"]),
                "kpi": {
                    "best_trio": f"({b['t1']:.4f}, ≥{b['t2']}, ≥${b['t3']})",
                    "best_mccs": b["n_mccs"],
                    "val_saldo": fmt_money(bv["saldo_usd"]),
                    "val_saldo_pos": bool(bv["saldo_usd"] >= 0),
                    "test_saldo": fmt_money(bt["saldo_usd"]),
                    "val_vp": fmt_int(bv["vp"]),
                    "val_fn": fmt_int(bv["fn"]),
                    "val_vp_usd": fmt_money(bv["vp_usd"]),
                    "val_fn_usd": fmt_money(bv["fn_usd"]),
                    "val_vn": fmt_int(bv["vn"]),
                    "val_fp": fmt_int(bv["fp"]),
                    "val_fp_usd": fmt_money(bv["fp_usd"]),
                    "val_fpr": fmt_pct(bv["fpr_pct"], 3),
                    "test_vp": fmt_int(bt["vp"]),
                    "test_fn": fmt_int(bt["fn"]),
                    "test_vp_usd": fmt_money(bt["vp_usd"]),
                    "test_fn_usd": fmt_money(bt["fn_usd"]),
                    "test_fp_usd": fmt_money(bt["fp_usd"]),
                    "test_fpr": fmt_pct(bt["fpr_pct"], 3),
                },
                "matrix_items": build_matrix_js_payload(items),
                "val_rows": format_table_rows(items, "val"),
                "test_rows": format_table_rows(items, "test"),
                "charts": build_tab_charts(key, items),
            }
        )
        matrix_payload[key] = tabs[-1]["matrix_items"]

    html = Template(HTML_TEMPLATE).render(tabs=tabs, matrix_json=json.dumps(matrix_payload, ensure_ascii=False))
    OUT_HTML.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Top 10 trios da REGRA TESTE ranqueados por Saldo = VP$ - (FP$ + FN$).")
    parser.add_argument("--from-json", action="store_true", help="Regenera o HTML a partir de top10_trios_saldo_online.json.")
    args = parser.parse_args()

    if args.from_json:
        if not OUT_JSON.exists():
            raise FileNotFoundError(f"JSON não encontrado: {OUT_JSON}")
        data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        data = compute_all_top10()
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    render_html(data)
    print(f"[ok] HTML salvo em {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    print(f"[ok] JSON salvo em {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)")

    for label, key in [("Top 10 · Todos os 3.000 Trios", "top10_all"), ("Top 10 · Estritamente 3D", "top10_strict3d")]:
        print(f"\n=== {label} ===")
        rows = []
        for p in data[key]:
            v, t = p["val"], p["test"]
            rows.append(
                {
                    "Rank": p["rank"],
                    "t1": f"{p['t1']:.4f}",
                    "t2": p["t2"],
                    "t3": p["t3"],
                    "val_VP": v["vp"],
                    "val_FN": v["fn"],
                    "val_FP": v["fp"],
                    "val_VN": v["vn"],
                    "val_VP$": v["vp_usd"],
                    "val_FP$": v["fp_usd"],
                    "val_FN$": v["fn_usd"],
                    "val_Saldo$": v["saldo_usd"],
                    "test_VP$": t["vp_usd"],
                    "test_FP$": t["fp_usd"],
                    "test_FN$": t["fn_usd"],
                    "test_Saldo$": t["saldo_usd"],
                }
            )
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
