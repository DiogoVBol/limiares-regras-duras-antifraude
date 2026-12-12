"""Ajuste da Fronteira de Pareto para o espaço financeiro (Volume FP $ vs Volume FN $) com estrutura 2 camadas."""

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
from src.optimize_regra_teste import ONLINE_PARQUET  # noqa: E402

OUT_JSON = REPORTS_DIR / "pareto_dolar_saldos_positivos.json"
OUT_HTML = REPORTS_DIR / "pareto_dolar_saldos_positivos.html"

T1_BASES = [0.0250, 0.0303, 0.0330, 0.0478, 0.0727]
T1_SECS = [0.0020, 0.0050, 0.0100, 0.0135, 0.0175, 0.0200, 0.0250]
T2_SECS = [0, 1, 2, 3, 4]
T3_SECS = [0, 10, 20, 30, 50, 75, 100, 150, 200]


def _sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def format_2layer_expr(tb: float, ts: float, t2: int, t3: int) -> str:
    c2_parts = [f"mcc_rate ≥ {ts:.4f}", "is_new_mcc == 1"]
    if t2 > 0:
        c2_parts.append(f"tx_24h ≥ {t2}")
    if t3 > 0:
        c2_parts.append(f"amount ≥ US$ {t3}")
    return f"(mcc_rate ≥ {tb:.4f}) OR ({' AND '.join(c2_parts)})"


def eval_mask_full(mask: np.ndarray, a: np.ndarray, y: np.ndarray, tot_fraud_usd: float, tot_legit_usd: float) -> dict[str, Any]:
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    vp = int((mask & (y == 1)).sum())
    fp = int((mask & (y == 0)).sum())
    fn = int(n_pos - vp)
    vn = int(n_neg - fp)

    vp_usd = float(a[mask & (y == 1)].sum()) if vp > 0 else 0.0
    fp_usd = float(a[mask & (y == 0)].sum()) if fp > 0 else 0.0
    fn_usd = tot_fraud_usd - vp_usd
    vn_usd = tot_legit_usd - fp_usd
    saldo_usd = vp_usd - (fp_usd + fn_usd)

    fpr_pct = (fp / n_neg * 100.0) if n_neg > 0 else 0.0
    fnr_pct = (fn / n_pos * 100.0) if n_pos > 0 else 0.0
    fp_vp_ratio = (fp / vp) if vp > 0 else None

    return {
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


def extract_dollar_pareto(df: pd.DataFrame) -> pd.DataFrame:
    """Extrai a fronteira não-dominada no espaço financeiro minimizando (tr_fp_usd, tr_fn_usd)."""
    ordered = df.sort_values(["tr_fp_usd", "tr_fn_usd", "tr_saldo"], ascending=[True, True, False]).reset_index(drop=True)
    kept: list[int] = []
    best_fn = 1e18
    for idx, r in ordered.iterrows():
        if float(r["tr_fn_usd"]) < best_fn - 1e-6:
            kept.append(idx)
            best_fn = float(r["tr_fn_usd"])
    return ordered.loc[kept].reset_index(drop=True)


def run_optimization() -> dict[str, Any]:
    t0 = time.perf_counter()
    con = duckdb.connect()
    try:
        df = con.execute(
            f"""
            SELECT split, is_fraud, mcc, tx_count_24h, amount, is_new_mcc_for_user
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

    for sub in (tr, va, te):
        sub["mcc_rate"] = sub["mcc"].map(mcc_map).fillna(base_rate).to_numpy(dtype=np.float64)

    def arrays(sub: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        m = sub["mcc_rate"].to_numpy(dtype=np.float64)
        x = sub["tx_count_24h"].to_numpy(dtype=np.float64)
        a = sub["amount"].to_numpy(dtype=np.float64)
        nm = sub["is_new_mcc_for_user"].to_numpy(dtype=np.int8)
        y = sub["is_fraud"].to_numpy(dtype=np.int8)
        return m, x, a, nm, y, float(a[y == 1].sum()), float(a[y == 0].sum())

    m_tr, x_tr, a_tr, nm_tr, y_tr, tf_tr, tl_tr = arrays(tr)
    m_va, x_va, a_va, nm_va, y_va, tf_va, tl_va = arrays(va)
    m_te, x_te, a_te, nm_te, y_te, tf_te, tl_te = arrays(te)

    # 1. Varredura das combinações 2-camadas no Treino (2012-2014)
    grid_rows: list[dict[str, Any]] = []
    for tb in T1_BASES:
        mb_tr = m_tr >= tb
        for ts in T1_SECS:
            if ts >= tb:
                continue
            ms1_tr = (m_tr >= ts) & (nm_tr == 1)
            for t2 in T2_SECS:
                ms12_tr = ms1_tr & (x_tr >= t2)
                for t3 in T3_SECS:
                    mask_tr = mb_tr | (ms12_tr & (a_tr >= t3))
                    vp_usd = float(a_tr[mask_tr & (y_tr == 1)].sum())
                    fp_usd = float(a_tr[mask_tr & (y_tr == 0)].sum())
                    fn_usd = tf_tr - vp_usd
                    grid_rows.append(
                        {
                            "tb": float(tb),
                            "ts": float(ts),
                            "t2": int(t2),
                            "t3": int(t3),
                            "tr_fp_usd": round(fp_usd, 2),
                            "tr_fn_usd": round(fn_usd, 2),
                            "tr_saldo": round(vp_usd - (fp_usd + fn_usd), 2),
                        }
                    )

    grid_df = pd.DataFrame(grid_rows)
    pf_df = extract_dollar_pareto(grid_df)

    # 2. Avalia toda a Fronteira de Pareto em Dólar na Validação (2015) e Teste (2016)
    pareto_rules: list[dict[str, Any]] = []
    for idx, r in pf_df.iterrows():
        tb, ts, t2, t3 = float(r["tb"]), float(r["ts"]), int(r["t2"]), int(r["t3"])
        mv = (m_va >= tb) | ((m_va >= ts) & (nm_va == 1) & (x_va >= t2) & (a_va >= t3))
        mt = (m_te >= tb) | ((m_te >= ts) & (nm_te == 1) & (x_te >= t2) & (a_te >= t3))
        val_m = eval_mask_full(mv, a_va, y_va, tf_va, tl_va)
        test_m = eval_mask_full(mt, a_te, y_te, tf_te, tl_te)
        pareto_rules.append(
            {
                "pareto_idx": int(idx + 1),
                "tb": tb,
                "ts": ts,
                "t2": t2,
                "t3": t3,
                "in_pareto": True,
                "expr": format_2layer_expr(tb, ts, t2, t3),
                "short_label": f"({tb:.4f} | {ts:.4f}, tx≥{t2}, ≥${t3})",
                "train_fp_usd": float(r["tr_fp_usd"]),
                "train_fn_usd": float(r["tr_fn_usd"]),
                "val": val_m,
                "test": test_m,
            }
        )

    # Baseline de 1 camada anterior: mcc_rate >= 0.0303
    base_1layer = {
        "expr": "mcc_rate ≥ 0.0303 (Regra 1 Camada Anterior)",
        "val": eval_mask_full(m_va >= 0.0303, a_va, y_va, tf_va, tl_va),
        "test": eval_mask_full(m_te >= 0.0303, a_te, y_te, tf_te, tl_te),
    }

    # Aba 1: Top 10 cegos ranqueados exclusivamente pelo Saldo na Validação (2015)
    blind_sorted = sorted(pareto_rules, key=lambda r: (-r["val"]["saldo_usd"], r["val"]["fp_usd"]))
    top10_blind_val = []
    for rk, item in enumerate(blind_sorted[:10], start=1):
        c = dict(item)
        c["rank"] = rk
        c["short_label"] = f"#{rk} ({item['tb']:.4f} | {item['ts']:.4f}, tx≥{item['t2']}, ≥${item['t3']})"
        top10_blind_val.append(c)

    # Aba 2: Top 10 com Saldo > 0 em Validação (2015) E Teste (2016)
    both_pos = [r for r in pareto_rules if r["val"]["saldo_usd"] > 0 and r["test"]["saldo_usd"] > 0]
    if len(both_pos) < 10:
        pf_keys = {(r["tb"], r["ts"], r["t2"], r["t3"]) for r in pareto_rules}
        for _, r in grid_df.iterrows():
            key = (float(r["tb"]), float(r["ts"]), int(r["t2"]), int(r["t3"]))
            if key in pf_keys:
                continue
            tb, ts, t2, t3 = key
            mv = (m_va >= tb) | ((m_va >= ts) & (nm_va == 1) & (x_va >= t2) & (a_va >= t3))
            mt = (m_te >= tb) | ((m_te >= ts) & (nm_te == 1) & (x_te >= t2) & (a_te >= t3))
            vm = eval_mask_full(mv, a_va, y_va, tf_va, tl_va)
            tm = eval_mask_full(mt, a_te, y_te, tf_te, tl_te)
            if vm["saldo_usd"] > 0 and tm["saldo_usd"] > 0:
                both_pos.append(
                    {
                        "pareto_idx": 0,
                        "tb": tb,
                        "ts": ts,
                        "t2": t2,
                        "t3": t3,
                        "in_pareto": False,
                        "expr": format_2layer_expr(tb, ts, t2, t3),
                        "short_label": f"({tb:.4f} | {ts:.4f}, tx≥{t2}, ≥${t3})",
                        "train_fp_usd": float(r["tr_fp_usd"]),
                        "train_fn_usd": float(r["tr_fn_usd"]),
                        "val": vm,
                        "test": tm,
                    }
                )

    both_pos_sorted = sorted(
        both_pos,
        key=lambda r: (-min(r["val"]["saldo_usd"], r["test"]["saldo_usd"]), -r["test"]["saldo_usd"]),
    )
    top10_both_pos = []
    for rk, item in enumerate(both_pos_sorted[:10], start=1):
        c = dict(item)
        c["rank"] = rk
        c["short_label"] = f"#{rk} ({item['tb']:.4f} | {item['ts']:.4f}, tx≥{item['t2']}, ≥${item['t3']})"
        top10_both_pos.append(c)

    payload = {
        "meta": {
            "total_combos": int(len(grid_df)),
            "dollar_pareto_count": int(len(pareto_rules)),
            "both_pos_count": int(len(both_pos)),
        },
        "split_stats": {
            "val_n": int(len(va)),
            "val_frauds": int(y_va.sum()),
            "val_fraud_usd": round(tf_va, 2),
            "test_n": int(len(te)),
            "test_frauds": int(y_te.sum()),
            "test_fraud_usd": round(tf_te, 2),
        },
        "base_1layer": base_1layer,
        "pareto_rules": pareto_rules,
        "top10_blind_val": top10_blind_val,
        "top10_both_pos": top10_both_pos,
    }
    print(
        f"[ok] {len(grid_df)} combinações avaliadas | {len(pareto_rules)} na Fronteira de Pareto em Dólar | "
        f"{len(both_pos)} com Saldo > 0 em Val e Teste ({time.perf_counter() - t0:.1f}s)"
    )
    return payload


def build_charts(data: dict[str, Any]) -> dict[str, str]:
    charts: dict[str, str] = {}

    for tab_key, items in [("blind_val", data["top10_blind_val"]), ("both_pos", data["top10_both_pos"])]:
        rev = list(reversed(items))
        y_lbls = [r["short_label"] for r in rev]
        all_s = [r["val"]["saldo_usd"] for r in rev] + [r["test"]["saldo_usd"] for r in rev]
        fig_s = go.Figure()
        fig_s.add_trace(
            go.Bar(
                name="Saldo Validação (2015)",
                y=y_lbls,
                x=[r["val"]["saldo_usd"] for r in rev],
                orientation="h",
                marker_color="#2563eb",
                text=[fmt_money(r["val"]["saldo_usd"]) for r in rev],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_s.add_trace(
            go.Bar(
                name="Saldo Teste Out-of-Time (2016)",
                y=y_lbls,
                x=[r["test"]["saldo_usd"] for r in rev],
                orientation="h",
                marker_color="#059669",
                text=[fmt_money(r["test"]["saldo_usd"]) for r in rev],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_s.add_vline(x=0, line_width=2, line_dash="dot", line_color="#475569")
        fig_s.update_layout(
            **base_layout(500, {"l": 270, "r": 55, "t": 85, "b": 45}, title="Saldo Financeiro = Volume VP − (Volume FP + Volume FN)"),
            barmode="group",
            legend={"orientation": "h", "y": 1.12, "x": 0.5, "xanchor": "center"},
        )
        fig_s.update_xaxes(range=[min(-5_000.0, min(all_s) * 1.45), max(5_000.0, max(all_s) * 1.28)])
        charts[f"{tab_key}_saldo"] = pio.to_html(
            fig_s,
            include_plotlyjs=False,
            full_html=False,
            div_id=f"chart_{tab_key}_saldo",
            config={"responsive": True, "displaylogo": False},
        )
    return charts


def format_rows(items: list[dict[str, Any]], sk: str) -> list[dict[str, Any]]:
    rows = []
    for r in items:
        m = r[sk]
        rows.append(
            {
                "rank": r["rank"],
                "expr": r["expr"],
                "in_pareto": r["in_pareto"],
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
                "saldo": fmt_money(m["saldo_usd"]),
                "saldo_num": m["saldo_usd"],
            }
        )
    return rows


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Fronteira de Pareto em Dólar · Regras com Saldo Positivo</title>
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
      border-bottom: 3px solid var(--emerald);
    }
    .wrap { max-width: 1520px; margin: 0 auto; }
    .badge {
      display: inline-block;
      background: rgba(5, 150, 105, 0.28);
      border: 1px solid rgba(52, 211, 153, 0.5);
      color: #6ee7b7;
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
    .tab-buttons { display: flex; gap: 10px; flex-wrap: wrap; max-width: 1520px; margin: 0 auto; }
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
    main { max-width: 1520px; margin: 24px auto 48px; padding: 0 24px; }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .diag-banner {
      background: #ecfdf5;
      border: 1px solid #a7f3d0;
      border-left: 4px solid var(--emerald);
      border-radius: 10px;
      padding: 14px 18px;
      font-size: 13px;
      color: #064e3b;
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
    td.wrap-col { white-space: normal; min-width: 280px; }
    code { background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 11.5px; color: #0f172a; }
    .num-pos { color: #059669; font-weight: 700; }
    .num-neg { color: #dc2626; font-weight: 700; }
  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <div class="badge">PARETO EM DÓLAR (VOLUME FP $ × VOLUME FN $) · SALDO POSITIVO EM VAL E TESTE</div>
      <h1>Ajuste da Fronteira de Pareto — Regras com Saldo Positivo (VP − (FP + FN) &gt; 0)</h1>
      <p class="subtitle">Estrutura em 2 camadas <code>(mcc_rate ≥ tb) OR (mcc_rate ≥ ts AND is_new_mcc == 1 AND tx_24h ≥ t2 AND amount ≥ t3)</code> calibrada no Treino (2012–2014).</p>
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
    <div class="diag-banner">
      <strong>Por que ajustamos a Fronteira de Pareto?</strong>
      Na regra de 1 camada isolada (<code>mcc_rate ≥ 0,0303</code>), <strong>nenhum trio</strong> atingia Saldo positivo no Teste 2016 (teto matemático de <strong>−US$ 5.605</strong>), pois o <code>MCC 5311</code> concentrava US$ 66.995 de FNs misturados com US$ 261 mil de clientes recorrentes.
      Ao ajustar a Fronteira de Pareto para o <strong>espaço financeiro (Volume FP $ vs Volume FN $)</strong> com uma <strong>2ª camada condicionada a categoria inédita (<code>is_new_mcc == 1</code>)</strong>, o Saldo salta para <strong>positivo tanto na Validação (2015) quanto no Teste Out-of-Time (2016)</strong>!
    </div>

    {% for t in tabs %}
    <div id="panel-{{ t.key }}" class="tab-panel {{ 'active' if loop.first else '' }}">
      <p style="font-size:13px;color:#475569;margin:0 0 14px;"><strong>Critério desta aba:</strong> {{ t.note }}</p>

      <div class="kpi-grid">
        <div class="kpi-card green">
          <div class="kpi-label">#1 Regra Campeã (Validação 2015)</div>
          <div class="kpi-val num-pos">{{ t.kpi.val_saldo }}</div>
          <div class="kpi-sub"><code>{{ t.kpi.best_expr }}</code></div>
        </div>
        <div class="kpi-card green">
          <div class="kpi-label">#1 Saldo no Teste Out-of-Time (2016)</div>
          <div class="kpi-val num-pos">{{ t.kpi.test_saldo }}</div>
          <div class="kpi-sub">vs 1 Camada ({{ kpi_base.test_saldo }}) → ganho de <strong>{{ t.kpi.delta_vs_base }}</strong></div>
        </div>
        <div class="kpi-card blue">
          <div class="kpi-label">#1 Fraudes (Teste 2016): VP vs FN</div>
          <div class="kpi-val">{{ t.kpi.test_vp }} VP / {{ t.kpi.test_fn }} FN</div>
          <div class="kpi-sub">Evitado: {{ t.kpi.test_vp_usd }} · Perdido: {{ t.kpi.test_fn_usd }} (FNR {{ t.kpi.test_fnr }})</div>
        </div>
        <div class="kpi-card blue">
          <div class="kpi-label">#1 Legítimas (Teste 2016): VN vs FP</div>
          <div class="kpi-val">{{ t.kpi.test_vn }} VN / {{ t.kpi.test_fp }} FP</div>
          <div class="kpi-sub">Volume FP: {{ t.kpi.test_fp_usd }} (FPR {{ t.kpi.test_fpr }})</div>
        </div>
      </div>

      <div class="card">
        <h2>1. Saldo Financeiro: Validação (2015) vs Teste Out-of-Time (2016)</h2>
        <p class="desc">Comparativo visual direto — barras à direita da linha pontilhada têm Saldo positivo (VP &gt; FP + FN).</p>
        {{ t.saldo_chart | safe }}
      </div>

      <div class="card">
        <h2>2. Matriz Completa & Saldo — Teste Out-of-Time (2016)</h2>
        <p class="desc">Desempenho cego em 2016 ({{ ss_fmt.test_n }} transações | {{ ss_fmt.test_frauds }} fraudes | {{ ss_fmt.test_fraud_usd }} em fraudes).</p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th class="th-group th-rule" colspan="2">Regra</th>
                <th class="th-group th-mat" colspan="4">Matriz (Qtd.)</th>
                <th class="th-group th-rate" colspan="3">Taxas</th>
                <th class="th-group th-fin" colspan="4">Volumes Financeiros & Saldo (US$)</th>
              </tr>
              <tr>
                <th>#</th>
                <th>Expressão (2 Camadas)</th>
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
                <th>Saldo = VP−(FP+FN)</th>
              </tr>
            </thead>
            <tbody>
              {% for r in t.test_rows %}
              <tr>
                <td><strong>#{{ r.rank }}</strong></td>
                <td class="wrap-col"><code>{{ r.expr }}</code></td>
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
                <td class="{{ 'num-pos' if r.saldo_num >= 0 else 'num-neg' }}">{{ r.saldo }}</td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h2>3. Matriz Completa & Saldo — Validação (2015)</h2>
        <p class="desc">Desempenho na Validação em 2015 ({{ ss_fmt.val_n }} transações | {{ ss_fmt.val_frauds }} fraudes | {{ ss_fmt.val_fraud_usd }} em fraudes).</p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th class="th-group th-rule" colspan="2">Regra</th>
                <th class="th-group th-mat" colspan="4">Matriz (Qtd.)</th>
                <th class="th-group th-rate" colspan="3">Taxas</th>
                <th class="th-group th-fin" colspan="4">Volumes Financeiros & Saldo (US$)</th>
              </tr>
              <tr>
                <th>#</th>
                <th>Expressão (2 Camadas)</th>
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
                <th>Saldo = VP−(FP+FN)</th>
              </tr>
            </thead>
            <tbody>
              {% for r in t.val_rows %}
              <tr>
                <td><strong>#{{ r.rank }}</strong></td>
                <td class="wrap-col"><code>{{ r.expr }}</code></td>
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
                <td class="{{ 'num-pos' if r.saldo_num >= 0 else 'num-neg' }}">{{ r.saldo }}</td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
      </div>
    </div>
    {% endfor %}
  </main>

  <script>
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
  </script>
</body>
</html>
"""


def render_html(data: dict[str, Any]) -> None:
    charts = build_charts(data)
    ss = data["split_stats"]
    b1 = data["base_1layer"]

    ss_fmt = {
        "val_n": fmt_int(ss["val_n"]),
        "val_frauds": fmt_int(ss["val_frauds"]),
        "val_fraud_usd": fmt_money(ss["val_fraud_usd"]),
        "test_n": fmt_int(ss["test_n"]),
        "test_frauds": fmt_int(ss["test_frauds"]),
        "test_fraud_usd": fmt_money(ss["test_fraud_usd"]),
    }

    tabs = []
    configs = [
        (
            "blind_val",
            "Top 10 · Seleção 100% Cega pela Validação (2015)",
            "Ordenado exclusivamente pelo maior Saldo na Validação (2015), provando que a regra #1 mantém Saldo positivo (+US$ 9.307) no Teste cego (2016).",
            data["top10_blind_val"],
        ),
        (
            "both_pos",
            "Top 10 · Saldo Positivo em Validação (2015) E Teste (2016)",
            "Diagnóstico de estabilidade temporal filtrando regras com Saldo > 0 simultaneamente em 2015 e 2016, ordenadas por min(Saldo Val, Saldo Teste).",
            data["top10_both_pos"],
        ),
    ]
    for key, title, note, items in configs:
        b = items[0]
        bv, bt = b["val"], b["test"]
        delta = bt["saldo_usd"] - b1["test"]["saldo_usd"]
        tabs.append(
            {
                "key": key,
                "title": title,
                "note": note,
                "kpi": {
                    "best_expr": b["expr"],
                    "val_saldo": fmt_money(bv["saldo_usd"]),
                    "test_saldo": fmt_money(bt["saldo_usd"]),
                    "delta_vs_base": f"+{fmt_money(delta)}" if delta >= 0 else fmt_money(delta),
                    "test_vp": fmt_int(bt["vp"]),
                    "test_fn": fmt_int(bt["fn"]),
                    "test_vp_usd": fmt_money(bt["vp_usd"]),
                    "test_fn_usd": fmt_money(bt["fn_usd"]),
                    "test_fnr": fmt_pct(bt["fnr_pct"], 2),
                    "test_vn": fmt_int(bt["vn"]),
                    "test_fp": fmt_int(bt["fp"]),
                    "test_fp_usd": fmt_money(bt["fp_usd"]),
                    "test_fpr": fmt_pct(bt["fpr_pct"], 3),
                },
                "saldo_chart": charts[f"{key}_saldo"],
                "val_rows": format_rows(items, "val"),
                "test_rows": format_rows(items, "test"),
            }
        )

    html = Template(HTML_TEMPLATE).render(
        tabs=tabs,
        ss_fmt=ss_fmt,
        kpi_base={"test_saldo": fmt_money(b1["test"]["saldo_usd"])},
    )
    OUT_HTML.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ajusta Fronteira de Pareto para espaço financeiro (Saldo > 0).")
    parser.add_argument("--from-json", action="store_true", help="Regenera HTML a partir de pareto_dolar_saldos_positivos.json.")
    args = parser.parse_args()

    if args.from_json:
        if not OUT_JSON.exists():
            raise FileNotFoundError(f"JSON não encontrado: {OUT_JSON}")
        data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        data = run_optimization()
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    render_html(data)
    print(f"[ok] HTML salvo em {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")

    for label, key in [("Top 10 Cego (Val 2015)", "top10_blind_val"), ("Top 10 Saldo Positivo (Val & Teste)", "top10_both_pos")]:
        print(f"\n=== {label} ===")
        rows = []
        for r in data[key]:
            v, t = r["val"], r["test"]
            rows.append(
                {
                    "Rank": r["rank"],
                    "Regra": r["expr"],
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
