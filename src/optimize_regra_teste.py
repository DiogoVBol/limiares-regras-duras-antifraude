"""Otimização da REGRA TESTE (Online) via Grade 3D (15 x 10 x 20 = 3.000 trios) e Fronteira de Pareto."""

from __future__ import annotations

import argparse
import json
import math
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
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.discover_rules import (  # noqa: E402
    FP_FIXED_COST_USD,
    FP_MARGIN_COST,
    PROCESSED_DIR,
    REPORTS_DIR,
    base_layout,
    eval_conditions_mask,
    extract_tree_rules,
    fmt_fptp,
    fmt_int,
    fmt_money,
    fmt_pct,
    format_rule_expr,
)

ONLINE_PARQUET = PROCESSED_DIR / "features_online.parquet"
OUT_JSON = REPORTS_DIR / "regra_teste_pareto_online.json"
OUT_HTML = REPORTS_DIR / "regra_teste_pareto_online.html"

# Grade exata: 15 x 10 x 20 = 3.000 trios
T1_VALUES = [0.0, 0.0020, 0.0050, 0.0100, 0.0135, 0.0175, 0.0200, 0.0250, 0.0303, 0.0330, 0.0478, 0.0727, 0.0900, 0.1918, 0.3700]
T2_VALUES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
T3_VALUES = [0, 10, 20, 30, 40, 50, 60, 75, 90, 100, 125, 150, 175, 200, 250, 300, 350, 400, 500, 750]

THREE_FEATURES = ["mcc_fraud_rate_train", "tx_count_24h", "amount"]


def _sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def eval_mask_metrics(mask: np.ndarray, y: np.ndarray, amt: np.ndarray) -> dict[str, Any]:
    """Calcula métricas estritamente em FP/FPR, FN/FNR e impacto financeiro (US$)."""
    n = int(len(y))
    pos_mask = y == 1
    neg_mask = ~pos_mask
    tp_mask = mask & pos_mask
    fp_mask = mask & neg_mask
    fn_mask = (~mask) & pos_mask

    tp = int(tp_mask.sum())
    fp = int(fp_mask.sum())
    fn = int(fn_mask.sum())
    tn = int((neg_mask & (~mask)).sum())

    total_pos = tp + fn
    total_neg = fp + tn
    total_fraud_usd = float(amt[pos_mask].sum())

    fnr_pct = (fn / total_pos * 100.0) if total_pos > 0 else 0.0
    fpr_pct = (fp / total_neg * 100.0) if total_neg > 0 else 0.0
    alert_rate_pct = ((tp + fp) / n * 100.0) if n > 0 else 0.0
    precision_pct = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    fp_tp_ratio = (fp / tp) if tp > 0 else None

    fraud_avoided_usd = float(amt[tp_mask].sum())
    fraud_missed_usd = float(amt[fn_mask].sum())
    fp_volume_usd = float(amt[fp_mask].sum())
    fn_value_pct = (fraud_missed_usd / total_fraud_usd * 100.0) if total_fraud_usd > 0 else 0.0

    fp_cost_usd = FP_MARGIN_COST * fp_volume_usd + FP_FIXED_COST_USD * fp
    net_gain_usd = fraud_avoided_usd - fp_cost_usd

    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "fpr_pct": round(fpr_pct, 4),
        "fnr_pct": round(fnr_pct, 2),
        "fn_value_pct": round(fn_value_pct, 2),
        "alert_rate_pct": round(alert_rate_pct, 4),
        "precision_pct": round(precision_pct, 2),
        "fp_tp_ratio": round(fp_tp_ratio, 2) if fp_tp_ratio is not None else None,
        "fraud_avoided_usd": round(fraud_avoided_usd, 2),
        "fraud_missed_usd": round(fraud_missed_usd, 2),
        "fp_volume_usd": round(fp_volume_usd, 2),
        "fp_cost_usd": round(fp_cost_usd, 2),
        "net_gain_usd": round(net_gain_usd, 2),
    }


def format_trio(t1: float, t2: int, t3: float) -> str:
    return f"mcc_fraud_rate_train >= {t1:.4f} AND tx_count_24h >= {int(t2)} AND amount >= {int(t3)}"


def extract_pareto_frontier(df: pd.DataFrame) -> pd.DataFrame:
    """Extrai pontos não-dominados minimizando (fpr_pct, fnr_pct)."""
    ordered = df.sort_values(["fpr_pct", "fnr_pct", "net_gain_usd"], ascending=[True, True, False]).reset_index(drop=True)
    kept_indices: list[int] = []
    best_fnr = 101.0
    for idx, row in ordered.iterrows():
        if float(row["fnr_pct"]) < best_fnr - 1e-9:
            kept_indices.append(idx)
            best_fnr = float(row["fnr_pct"])
    return ordered.loc[kept_indices].reset_index(drop=True)


def eval_trio_on_split(
    mcc_arr: np.ndarray,
    tx_arr: np.ndarray,
    amt_arr: np.ndarray,
    y_arr: np.ndarray,
    t1: float,
    t2: int,
    t3: float,
) -> dict[str, Any]:
    mask = (mcc_arr >= t1) & (tx_arr >= t2) & (amt_arr >= t3)
    return eval_mask_metrics(mask, y_arr, amt_arr)


def run_optimization() -> dict[str, Any]:
    assert len(T1_VALUES) == 15 and len(T2_VALUES) == 10 and len(T3_VALUES) == 20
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

    tr = df[df["split"] == "train"].copy().reset_index(drop=True)
    va = df[df["split"] == "val"].copy().reset_index(drop=True)
    te = df[df["split"] == "test"].copy().reset_index(drop=True)

    # Target Encoding suavizado calculado exclusivamente no Treino (2012-2014)
    base_rate = float(tr["is_fraud"].mean())
    mcc_agg = tr.groupby("mcc")["is_fraud"].agg(["count", "sum"])
    mcc_rates_series = (mcc_agg["sum"] + 500.0 * base_rate) / (mcc_agg["count"] + 500.0)
    mcc_map = mcc_rates_series.to_dict()

    for sub in (tr, va, te):
        sub["mcc_fraud_rate_train"] = sub["mcc"].map(mcc_map).fillna(base_rate).to_numpy(dtype=np.float64)

    mcc_counts_by_t1 = {f"{t1:.4f}": int((mcc_rates_series >= t1).sum()) for t1 in T1_VALUES}

    m_tr = tr["mcc_fraud_rate_train"].to_numpy(dtype=np.float64)
    x_tr = tr["tx_count_24h"].to_numpy(dtype=np.float64)
    a_tr = tr["amount"].to_numpy(dtype=np.float64)
    y_tr = tr["is_fraud"].to_numpy(dtype=np.int8)

    m_va = va["mcc_fraud_rate_train"].to_numpy(dtype=np.float64)
    x_va = va["tx_count_24h"].to_numpy(dtype=np.float64)
    a_va = va["amount"].to_numpy(dtype=np.float64)
    y_va = va["is_fraud"].to_numpy(dtype=np.int8)

    m_te = te["mcc_fraud_rate_train"].to_numpy(dtype=np.float64)
    x_te = te["tx_count_24h"].to_numpy(dtype=np.float64)
    a_te = te["amount"].to_numpy(dtype=np.float64)
    y_te = te["is_fraud"].to_numpy(dtype=np.int8)

    n_pos_tr = int(y_tr.sum())
    n_neg_tr = int(len(y_tr) - n_pos_tr)

    # 1. Avaliação vetorizada da grade exata 15 x 10 x 20 = 3.000 trios no Treino
    grid_rows: list[dict[str, Any]] = []
    for t1 in T1_VALUES:
        mask1 = m_tr >= t1
        for t2 in T2_VALUES:
            mask12 = mask1 & (x_tr >= t2)
            a_sub = a_tr[mask12]
            y_sub = y_tr[mask12]
            for t3 in T3_VALUES:
                m3 = a_sub >= t3
                y_hit = y_sub[m3]
                a_hit = a_sub[m3]
                tp = int(y_hit.sum())
                fp = int(len(y_hit) - tp)
                fn = int(n_pos_tr - tp)
                fpr_pct = (fp / n_neg_tr * 100.0) if n_neg_tr > 0 else 0.0
                fnr_pct = (fn / n_pos_tr * 100.0) if n_pos_tr > 0 else 0.0
                fraud_avoided = float(a_hit[y_hit == 1].sum()) if tp > 0 else 0.0
                fp_vol = float(a_hit[y_hit == 0].sum()) if fp > 0 else 0.0
                fp_cost = 0.02 * fp_vol + 2.0 * fp
                net_gain = fraud_avoided - fp_cost
                grid_rows.append(
                    {
                        "t1": float(t1),
                        "t2": int(t2),
                        "t3": int(t3),
                        "n_mccs": mcc_counts_by_t1[f"{t1:.4f}"],
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "fpr_pct": round(fpr_pct, 4),
                        "fnr_pct": round(fnr_pct, 2),
                        "net_gain_usd": round(net_gain, 2),
                        "is_strict_3d": bool(t1 > 0.0 and t2 >= 1 and t3 > 0),
                    }
                )

    grid_df = pd.DataFrame(grid_rows)
    assert len(grid_df) == 3000, f"Esperado 3000 trios, obtido {len(grid_df)}"

    # 2. Extração das Fronteiras de Pareto no Treino (Livre e Estritamente 3D)
    pareto_free_df = extract_pareto_frontier(grid_df)
    pareto_3d_df = extract_pareto_frontier(grid_df[grid_df["is_strict_3d"]].copy())

    def enrich_pareto(p_df: pd.DataFrame) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, row in p_df.iterrows():
            t1, t2, t3 = float(row["t1"]), int(row["t2"]), int(row["t3"])
            tr_m = eval_trio_on_split(m_tr, x_tr, a_tr, y_tr, t1, t2, t3)
            va_m = eval_trio_on_split(m_va, x_va, a_va, y_va, t1, t2, t3)
            te_m = eval_trio_on_split(m_te, x_te, a_te, y_te, t1, t2, t3)
            out.append(
                {
                    "idx": int(idx + 1),
                    "t1": t1,
                    "t2": t2,
                    "t3": t3,
                    "n_mccs": int(row["n_mccs"]),
                    "expr": format_trio(t1, t2, t3),
                    "train": tr_m,
                    "val": va_m,
                    "test": te_m,
                }
            )
        return out

    pareto_free = enrich_pareto(pareto_free_df)
    pareto_3d = enrich_pareto(pareto_3d_df)

    # Nuvem amostrada de pontos dominados para o gráfico (mantém 100% da escala sem pesar o HTML)
    pareto_keys = {(p["t1"], p["t2"], p["t3"]) for p in pareto_free}
    dom_df = grid_df[~grid_df.apply(lambda r: (r["t1"], r["t2"], r["t3"]) in pareto_keys, axis=1)].copy()
    dom_df = dom_df[dom_df["fpr_pct"] <= 35.0]
    if len(dom_df) > 900:
        dom_df = dom_df.sample(n=900, random_state=42)
    dominated_cloud = [
        {
            "t1": float(r["t1"]),
            "t2": int(r["t2"]),
            "t3": int(r["t3"]),
            "fpr_pct": float(r["fpr_pct"]),
            "fnr_pct": float(r["fnr_pct"]),
            "net_gain_usd": float(r["net_gain_usd"]),
        }
        for _, r in dom_df.iterrows()
    ]

    # 3. Seleção de Perfis Recomendados na Validação (2015) e verificação no Teste (2016)
    def pick_profile(candidates: list[dict[str, Any]], key_fn: Any, fallback_fn: Any) -> dict[str, Any]:
        return key_fn(candidates) if candidates else fallback_fn()

    # Perfil 1: Cirúrgico (FPR_val <= 0,10%)
    cands_surg = [p for p in pareto_free if p["val"]["fpr_pct"] <= 0.10]
    prof_surgical = pick_profile(
        cands_surg,
        lambda cs: min(cs, key=lambda p: (p["val"]["fnr_pct"], -p["val"]["net_gain_usd"])),
        lambda: min(pareto_free, key=lambda p: (p["val"]["fpr_pct"], p["val"]["fnr_pct"])),
    )

    # Perfil 2: Joelho (Elbow) dentro de FPR_val <= 2,0%
    cands_elbow = [p for p in pareto_free if p["val"]["fpr_pct"] <= 2.0]
    prof_elbow = pick_profile(
        cands_elbow,
        lambda cs: min(cs, key=lambda p: math.sqrt((p["val"]["fpr_pct"] / 2.0) ** 2 + (p["val"]["fnr_pct"] / 100.0) ** 2)),
        lambda: min(pareto_free, key=lambda p: p["val"]["fpr_pct"]),
    )

    # Perfil 3: Campeão Financeiro (Pareto Livre)
    prof_best_free = max(pareto_free, key=lambda p: (p["val"]["net_gain_usd"], -p["val"]["fpr_pct"]))

    # Perfil 4: Campeão Estritamente 3D (t1 > 0, t2 >= 1, t3 > 0)
    prof_best_3d = max(pareto_3d, key=lambda p: (p["val"]["net_gain_usd"], -p["val"]["fpr_pct"]))

    # Perfil 5: Agressivo / Step-up 2FA (FPR_val <= 2,5%)
    cands_2fa = [p for p in pareto_free if p["val"]["fpr_pct"] <= 2.5]
    prof_2fa = pick_profile(
        cands_2fa,
        lambda cs: min(cs, key=lambda p: (p["val"]["fnr_pct"], -p["val"]["net_gain_usd"])),
        lambda: max(pareto_free, key=lambda p: p["val"]["net_gain_usd"]),
    )

    # 4. Baselines nas mesmas 3 variáveis
    # Baseline A: Percentis P95 Isolados
    p95_t1, p95_t2, p95_t3 = 0.0135, 6, 180
    baseline_p95 = {
        "id": "BASE_P95",
        "label": "Baseline · Percentis P95 Isolados",
        "tag": "Percentil Isolado",
        "t1": p95_t1,
        "t2": p95_t2,
        "t3": p95_t3,
        "n_mccs": mcc_counts_by_t1["0.0135"],
        "expr": format_trio(p95_t1, p95_t2, p95_t3),
        "train": eval_trio_on_split(m_tr, x_tr, a_tr, y_tr, p95_t1, p95_t2, p95_t3),
        "val": eval_trio_on_split(m_va, x_va, a_va, y_va, p95_t1, p95_t2, p95_t3),
        "test": eval_trio_on_split(m_te, x_te, a_te, y_te, p95_t1, p95_t2, p95_t3),
    }

    # Baseline B: Árvore de Decisão Rasa (d=3) restrita às 3 variáveis
    dt = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, class_weight="balanced", random_state=42)
    dt.fit(tr[THREE_FEATURES].to_numpy(dtype=np.float32), y_tr)
    best_tree_leaf = None
    best_tree_net = -1e18
    for conds, _ in extract_tree_rules(dt, THREE_FEATURES, "Árvore d=3"):
        tm = eval_conditions_mask(tr, conds)
        m = eval_mask_metrics(tm, y_tr, a_tr)
        if m["tp"] >= 15 and m["fpr_pct"] <= 15.0 and m["net_gain_usd"] > best_tree_net:
            best_tree_net = m["net_gain_usd"]
            best_tree_leaf = conds
    assert best_tree_leaf is not None, "Nenhuma folha válida encontrada pela árvore d=3"
    baseline_tree = {
        "id": "BASE_TREE",
        "label": "Baseline · Árvore Rasa (d=3)",
        "tag": "Árvore d=3",
        "expr": format_rule_expr(best_tree_leaf),
        "train": eval_mask_metrics(eval_conditions_mask(tr, best_tree_leaf), y_tr, a_tr),
        "val": eval_mask_metrics(eval_conditions_mask(va, best_tree_leaf), y_va, a_va),
        "test": eval_mask_metrics(eval_conditions_mask(te, best_tree_leaf), y_te, a_te),
    }

    profiles = [
        {"id": "P_SURGICAL", "label": "1. Cirúrgico (FPR ≤ 0,10%)", "tag": "Pareto Livre", **prof_surgical},
        {"id": "P_ELBOW", "label": "2. Joelho (Equilíbrio FP × FN)", "tag": "Pareto Livre", **prof_elbow},
        {"id": "P_BEST_FREE", "label": "3. Campeão Financeiro (Pareto Livre)", "tag": "Pareto Livre", **prof_best_free},
        {"id": "P_BEST_3D", "label": "4. Campeão Estritamente 3D", "tag": "Pareto 3D", **prof_best_3d},
        {"id": "P_2FA", "label": "5. Step-up / 2FA (FPR ≤ 2,5%)", "tag": "Pareto Livre", **prof_2fa},
        baseline_tree,
        baseline_p95,
    ]

    # 5. Superfície 2D (tx_count_24h x amount) fixando t1 no valor do Campeão Estritamente 3D (Validação 2015)
    t1_slice = float(prof_best_3d["t1"])
    m_va_slice = m_va >= t1_slice
    z_fpr: list[list[float]] = []
    z_net: list[list[float]] = []
    z_fnr: list[list[float]] = []
    for t2 in T2_VALUES:
        row_fpr, row_net, row_fnr = [], [], []
        m12 = m_va_slice & (x_va >= t2)
        for t3 in T3_VALUES:
            mm = m12 & (a_va >= t3)
            met = eval_mask_metrics(mm, y_va, a_va)
            row_fpr.append(round(met["fpr_pct"], 3))
            row_net.append(round(met["net_gain_usd"], 0))
            row_fnr.append(round(met["fnr_pct"], 1))
        z_fpr.append(row_fpr)
        z_net.append(row_net)
        z_fnr.append(row_fnr)

    payload = {
        "grid_meta": {
            "n_t1": len(T1_VALUES),
            "n_t2": len(T2_VALUES),
            "n_t3": len(T3_VALUES),
            "total_trios": len(grid_df),
            "t1_values": T1_VALUES,
            "t2_values": T2_VALUES,
            "t3_values": T3_VALUES,
            "pareto_free_count": len(pareto_free),
            "pareto_3d_count": len(pareto_3d),
            "dominated_pct": round((1.0 - len(pareto_free) / len(grid_df)) * 100.0, 1),
        },
        "split_stats": {
            "train_n": len(tr),
            "train_frauds": n_pos_tr,
            "val_n": len(va),
            "val_frauds": int(y_va.sum()),
            "test_n": len(te),
            "test_frauds": int(y_te.sum()),
        },
        "dominated_cloud": dominated_cloud,
        "pareto_free": pareto_free,
        "pareto_3d": pareto_3d,
        "profiles": profiles,
        "heatmap_slice": {
            "t1_fixed": t1_slice,
            "n_mccs": mcc_counts_by_t1[f"{t1_slice:.4f}"],
            "t2_values": T2_VALUES,
            "t3_values": T3_VALUES,
            "z_fpr": z_fpr,
            "z_net": z_net,
            "z_fnr": z_fnr,
        },
    }
    print(f"[ok] Grade 3D ({len(grid_df)} trios) e Fronteiras de Pareto calculadas em {time.perf_counter() - t0:.1f}s")
    return payload


def build_charts(data: dict[str, Any]) -> dict[str, str]:
    pf = data["pareto_free"]
    p3 = data["pareto_3d"]
    cloud = data["dominated_cloud"]
    profs = data["profiles"]
    by_id = {p["id"]: p for p in profs}

    all_fprs = (
        [c["fpr_pct"] for c in cloud]
        + [p["train"]["fpr_pct"] for p in pf]
        + [p["val"]["fpr_pct"] for p in pf]
        + [p["test"]["fpr_pct"] for p in pf]
    )
    x_log_min = math.log10(0.005)
    x_log_max = math.log10(min(30.0, max(max(all_fprs + [3.0]) * 1.2, 5.0)))

    # 1. Nuvem de 3.000 Trios + Fronteira de Pareto (Treino vs Validação)
    fig_cloud = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=("Treino (2012–2014): Nuvem 3D & Fronteira de Pareto", "Validação (2015): Estabilidade da Fronteira"),
        horizontal_spacing=0.07,
    )

    for col_idx, sk in [(1, "train"), (2, "val")]:
        fig_cloud.add_shape(
            type="rect",
            x0=0.005,
            x1=0.5,
            y0=0,
            y1=25,
            fillcolor="rgba(16, 185, 129, 0.08)",
            line_width=0,
            layer="below",
            row=1,
            col=col_idx,
        )
        if col_idx == 1:
            fig_cloud.add_trace(
                go.Scatter(
                    x=[max(c["fpr_pct"], 0.005) for c in cloud],
                    y=[c["fnr_pct"] for c in cloud],
                    mode="markers",
                    name="Trios Dominados (amostra)",
                    marker={"size": 5, "color": "#cbd5e1", "opacity": 0.65},
                    hovertext=[
                        f"Dominado: mcc>={c['t1']:.4f} & tx>={c['t2']} & amt>={c['t3']}<br>FPR: {c['fpr_pct']:.3f}% | FNR: {c['fnr_pct']:.1f}% | Net: {fmt_money(c['net_gain_usd'])}"
                        for c in cloud
                    ],
                    hoverinfo="text",
                ),
                row=1,
                col=1,
            )

        fig_cloud.add_trace(
            go.Scatter(
                x=[max(p[sk]["fpr_pct"], 0.005) for p in pf],
                y=[p[sk]["fnr_pct"] for p in pf],
                mode="lines+markers",
                name="Fronteira de Pareto Livre",
                legendgroup="pf",
                showlegend=(col_idx == 1),
                line={"color": "#2563eb", "width": 3},
                marker={"size": 7, "color": "#2563eb"},
                hovertext=[
                    f"<b>Pareto Livre #{p['idx']}</b><br>{p['expr']}<br>FP: {fmt_int(p[sk]['fp'])} ({p[sk]['fpr_pct']:.3f}%) | FN: {fmt_int(p[sk]['fn'])} ({p[sk]['fnr_pct']:.1f}%)<br>Ganho Líq.: {fmt_money(p[sk]['net_gain_usd'])}"
                    for p in pf
                ],
                hoverinfo="text",
            ),
            row=1,
            col=col_idx,
        )

        fig_cloud.add_trace(
            go.Scatter(
                x=[max(p[sk]["fpr_pct"], 0.005) for p in p3],
                y=[p[sk]["fnr_pct"] for p in p3],
                mode="lines+markers",
                name="Fronteira Estritamente 3D (t1>0, t2≥1, t3>0)",
                legendgroup="p3",
                showlegend=(col_idx == 1),
                line={"color": "#7c3aed", "width": 2.5, "dash": "dash"},
                marker={"size": 6, "color": "#7c3aed"},
                hovertext=[
                    f"<b>Pareto 3D #{p['idx']}</b><br>{p['expr']}<br>FP: {fmt_int(p[sk]['fp'])} ({p[sk]['fpr_pct']:.3f}%) | FN: {fmt_int(p[sk]['fn'])} ({p[sk]['fnr_pct']:.1f}%)<br>Ganho Líq.: {fmt_money(p[sk]['net_gain_usd'])}"
                    for p in p3
                ],
                hoverinfo="text",
            ),
            row=1,
            col=col_idx,
        )

        highlights = [
            ("P_BEST_FREE", "Campeão Financeiro", "#059669", "star", 15),
            ("P_BEST_3D", "Campeão 3D", "#6d28d9", "diamond", 13),
            ("P_ELBOW", "Joelho (Elbow)", "#0284c7", "triangle-up", 13),
            ("BASE_TREE", "Árvore Rasa (d=3)", "#ea580c", "square", 11),
            ("BASE_P95", "Baseline P95 Isolado", "#dc2626", "x", 12),
        ]
        for pid, plabel, pcolor, psym, psize in highlights:
            p = by_id[pid]
            m = p[sk]
            fig_cloud.add_trace(
                go.Scatter(
                    x=[max(m["fpr_pct"], 0.005)],
                    y=[m["fnr_pct"]],
                    mode="markers",
                    name=plabel,
                    legendgroup=pid,
                    showlegend=(col_idx == 1),
                    marker={"size": psize, "color": pcolor, "symbol": psym, "line": {"width": 1.2, "color": "#ffffff"}},
                    hovertext=[
                        f"<b>{plabel}</b><br>{p['expr']}<br>FP: {fmt_int(m['fp'])} ({m['fpr_pct']:.3f}%) | FN: {fmt_int(m['fn'])} ({m['fnr_pct']:.1f}%)<br>Ganho Líq.: {fmt_money(m['net_gain_usd'])}"
                    ],
                    hoverinfo="text",
                ),
                row=1,
                col=col_idx,
            )

    fig_cloud.update_layout(
        **base_layout(480, {"l": 65, "r": 25, "t": 105, "b": 55}, title="Grade 3D (3.000 trios) vs Fronteiras de Pareto — FPR (%) vs FNR (%)"),
        legend={"orientation": "h", "y": 1.16, "x": 0.5, "xanchor": "center"},
    )
    fig_cloud.update_xaxes(
        type="log",
        range=[x_log_min, x_log_max],
        tickvals=[0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0],
        ticktext=["0,005%", "0,01%", "0,05%", "0,1%", "0,25%", "0,5%", "1%", "2,5%", "5%", "10%", "25%"],
        title_text="Taxa de Falso Positivo — FPR (%) em escala log",
    )
    fig_cloud.update_yaxes(range=[-5, 106], ticksuffix="%")
    fig_cloud.update_yaxes(title_text="Taxa de Falso Negativo — FNR (%)", row=1, col=1)

    # 2. Estabilidade Temporal: Validação 2015 vs Teste Out-of-Time 2016
    fig_stab = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=("Fronteira de Pareto Livre (Val 2015 vs Teste 2016)", "Fronteira Estritamente 3D (Val 2015 vs Teste 2016)"),
        horizontal_spacing=0.07,
    )
    for col_idx, curve_data in [(1, pf), (2, p3)]:
        for sk, slabel, scolor, sdash in [
            ("val", "Validação 2015", "#2563eb", "solid"),
            ("test", "Teste Out-of-Time 2016", "#dc2626", "dash"),
        ]:
            fig_stab.add_trace(
                go.Scatter(
                    x=[max(p[sk]["fpr_pct"], 0.005) for p in curve_data],
                    y=[p[sk]["fnr_pct"] for p in curve_data],
                    mode="lines+markers",
                    name=slabel,
                    legendgroup=sk,
                    showlegend=(col_idx == 1),
                    line={"color": scolor, "width": 2.8, "dash": sdash},
                    marker={"size": 6},
                    hovertext=[
                        f"<b>#{p['idx']} ({slabel})</b><br>{p['expr']}<br>FP: {fmt_int(p[sk]['fp'])} ({p[sk]['fpr_pct']:.3f}%) | FN: {fmt_int(p[sk]['fn'])} ({p[sk]['fnr_pct']:.1f}%)<br>Ganho Líq.: {fmt_money(p[sk]['net_gain_usd'])}"
                        for p in curve_data
                    ],
                    hoverinfo="text",
                ),
                row=1,
                col=col_idx,
            )
    fig_stab.update_layout(
        **base_layout(430, {"l": 65, "r": 25, "t": 90, "b": 55}, title="Estabilidade Temporal Out-of-Time das Fronteiras de Pareto"),
        legend={"orientation": "h", "y": 1.14, "x": 0.5, "xanchor": "center"},
    )
    fig_stab.update_xaxes(
        type="log",
        range=[math.log10(0.008), math.log10(8.0)],
        tickvals=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
        ticktext=["0,01%", "0,05%", "0,1%", "0,25%", "0,5%", "1%", "2,5%", "5%"],
        title_text="FPR (%) — escala log",
    )
    fig_stab.update_yaxes(range=[-5, 105], ticksuffix="%")
    fig_stab.update_yaxes(title_text="Taxa de Falso Negativo — FNR (%)", row=1, col=1)

    # 3. Heatmap 2D (10 x 20) na Validação fixando t1 do Campeão 3D
    hm = data["heatmap_slice"]
    x_lbls = [f"≥${t3}" for t3 in hm["t3_values"]]
    y_lbls = [f"≥{t2} tx" for t2 in hm["t2_values"]]
    hover_hm = [
        [
            f"tx_24h ≥ {hm['t2_values'][r]} & amount ≥ US$ {hm['t3_values'][c]}<br>FPR: {hm['z_fpr'][r][c]:.3f}%<br>FNR: {hm['z_fnr'][r][c]:.1f}%<br>Ganho Líquido: {fmt_money(hm['z_net'][r][c])}"
            for c in range(len(hm["t3_values"]))
        ]
        for r in range(len(hm["t2_values"]))
    ]
    fig_hm = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=("Taxa de Falso Positivo — FPR (%)", "Ganho Líquido — US$"),
        horizontal_spacing=0.10,
    )
    fig_hm.add_trace(
        go.Heatmap(
            z=hm["z_fpr"],
            x=x_lbls,
            y=y_lbls,
            colorscale="YlOrRd",
            colorbar={"title": "FPR%", "x": 0.44, "len": 0.9},
            text=hover_hm,
            hoverinfo="text",
        ),
        row=1,
        col=1,
    )
    fig_hm.add_trace(
        go.Heatmap(
            z=hm["z_net"],
            x=x_lbls,
            y=y_lbls,
            colorscale="YlGn",
            colorbar={"title": "US$", "x": 1.01, "len": 0.9},
            text=hover_hm,
            hoverinfo="text",
        ),
        row=1,
        col=2,
    )
    fig_hm.update_layout(
        **base_layout(
            420,
            {"l": 70, "r": 55, "t": 80, "b": 65},
            title=f"Fatia 2D na Validação (2015) fixando mcc_fraud_rate_train ≥ {hm['t1_fixed']:.4f} ({hm['n_mccs']} MCCs)",
        )
    )
    fig_hm.update_xaxes(tickangle=-35)

    # 4. Barras Horizontais: FP vs FN nos Perfis Recomendados & Baselines
    profs_rev = list(reversed(profs))
    y_names = [p["label"] for p in profs_rev]
    max_val_cnt = max([max(p["val"]["fp"], p["val"]["fn"]) for p in profs_rev] + [1])
    max_test_cnt = max([max(p["test"]["fp"], p["test"]["fn"]) for p in profs_rev] + [1])

    fig_bars = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=("Validação (2015) — Qtd. FP vs FN", "Teste Out-of-Time (2016) — Qtd. FP vs FN"),
        horizontal_spacing=0.08,
    )
    for col_idx, sk in [(1, "val"), (2, "test")]:
        fig_bars.add_trace(
            go.Bar(
                name="Falsos Positivos (FP)",
                y=y_names,
                x=[p[sk]["fp"] for p in profs_rev],
                orientation="h",
                marker_color="#f59e0b",
                text=[fmt_int(p[sk]["fp"]) for p in profs_rev],
                textposition="outside",
                cliponaxis=False,
                customdata=[p[sk]["fpr_pct"] for p in profs_rev],
                hovertemplate="%{y}<br>FP: %{text} (FPR %{customdata:.3f}%)<extra></extra>",
                legendgroup="fp",
                showlegend=(col_idx == 1),
            ),
            row=1,
            col=col_idx,
        )
        fig_bars.add_trace(
            go.Bar(
                name="Falsos Negativos (FN)",
                y=y_names,
                x=[p[sk]["fn"] for p in profs_rev],
                orientation="h",
                marker_color="#dc2626",
                text=[fmt_int(p[sk]["fn"]) for p in profs_rev],
                textposition="outside",
                cliponaxis=False,
                customdata=[p[sk]["fnr_pct"] for p in profs_rev],
                hovertemplate="%{y}<br>FN: %{text} (FNR %{customdata:.1f}%)<extra></extra>",
                legendgroup="fn",
                showlegend=(col_idx == 1),
            ),
            row=1,
            col=col_idx,
        )
    fig_bars.update_layout(
        **base_layout(460, {"l": 235, "r": 40, "t": 85, "b": 42}),
        barmode="group",
        legend={"orientation": "h", "y": 1.13, "x": 0.5, "xanchor": "center"},
    )
    fig_bars.update_xaxes(range=[0, max_val_cnt * 1.28], row=1, col=1)
    fig_bars.update_xaxes(range=[0, max_test_cnt * 1.28], row=1, col=2)

    return {
        "cloud": pio.to_html(fig_cloud, include_plotlyjs=False, full_html=False, div_id="chart_pareto_cloud", config={"responsive": True, "displaylogo": False}),
        "stability": pio.to_html(fig_stab, include_plotlyjs=False, full_html=False, div_id="chart_pareto_stability", config={"responsive": True, "displaylogo": False}),
        "heatmap": pio.to_html(fig_hm, include_plotlyjs=False, full_html=False, div_id="chart_heatmap_3d", config={"responsive": True, "displaylogo": False}),
        "bars": pio.to_html(fig_bars, include_plotlyjs=False, full_html=False, div_id="chart_profiles_fp_fn", config={"responsive": True, "displaylogo": False}),
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>REGRA TESTE (Online) · Otimização por Fronteira de Pareto 3D</title>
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
      --purple: #6d28d9;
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
      padding: 26px 32px 22px;
      border-bottom: 3px solid var(--blue);
    }
    .wrap { max-width: 1440px; margin: 0 auto; }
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
    main { max-width: 1440px; margin: 24px auto 48px; padding: 0 24px; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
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
    .kpi-card.purple { border-top: 3px solid var(--purple); }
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
    .info-banner {
      background: #eff6ff;
      border: 1px solid #bfdbfe;
      border-left: 4px solid var(--blue);
      border-radius: 10px;
      padding: 14px 18px;
      margin-bottom: 20px;
      font-size: 13px;
    }
    .plotly-graph-div { width: 100% !important; }
    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }
    th { background: #f8fafc; color: var(--slate-600); font-weight: 700; font-size: 11px; text-transform: uppercase; }
    th.th-group { text-align: center; font-size: 11px; letter-spacing: 0.04em; border-bottom: 2px solid var(--border); }
    th.th-val { background: #eff6ff; color: #1e40af; }
    th.th-test { background: #fef2f2; color: #991b1b; }
    th.th-rule { background: #f1f5f9; color: #334155; }
    tbody tr:nth-child(even) td { background: #fcfdff; }
    tbody tr:hover td { background: #f1f5f9; }
    td.wrap-col { white-space: normal; min-width: 240px; }
    code { background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 11.5px; color: #0f172a; }
    .tag { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
    .tag-free { background: #dbeafe; color: #1e40af; }
    .tag-3d { background: #ede9fe; color: #5b21b6; }
    .tag-tree { background: #ffedd5; color: #9a3412; }
    .tag-p95 { background: #fee2e2; color: #991b1b; }
    .num-pos { color: #059669; font-weight: 700; }
    .num-neg { color: #dc2626; font-weight: 700; }
    .tab-buttons { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }
    .tab-btn {
      border: 1px solid var(--border);
      background: #f8fafc;
      color: var(--slate-600);
      font-weight: 700;
      font-size: 13px;
      padding: 7px 14px;
      border-radius: 8px;
      cursor: pointer;
    }
    .tab-btn.active { background: var(--slate-900); color: #ffffff; border-color: var(--slate-900); }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <div class="badge">LABORATÓRIO DE LIMIARES · FRONTEIRA DE PARETO 3D (ONLINE TRANSACTION)</div>
      <h1>REGRA TESTE — Otimização Conjunta de 3 Variáveis (15 × 10 × 20 = 3.000 Trios)</h1>
      <p class="subtitle">Regra: <code>mcc_fraud_rate_train ≥ t1 AND tx_count_24h ≥ t2 AND amount ≥ t3</code> · Calibração no Treino (2012–2014), Escolha na Validação (2015) e Prova no Teste Out-of-Time (2016).</p>
    </div>
  </header>

  <main>
    <div class="info-banner">
      <strong>Grade exata avaliada:</strong>
      <strong>15</strong> cortes de <code>mcc_fraud_rate_train</code> × <strong>10</strong> cortes de <code>tx_count_24h</code> × <strong>20</strong> cortes de <code>amount</code> = <strong>{{ kpi.total_trios }} trios</strong>.
      Comparamos a <strong>Fronteira de Pareto Livre</strong> (permite <code>t2=0</code> ou <code>t3=0</code> para detectar redundâncias) contra a <strong>Fronteira Estritamente 3D</strong> (força as 3 variáveis ativas: <code>t1 &gt; 0, t2 ≥ 1, t3 &gt; 0</code>), além dos baselines <strong>Árvore Rasa (d=3)</strong> e <strong>Percentis P95 Isolados</strong>.
    </div>

    <div class="kpi-grid">
      <div class="kpi-card blue">
        <div class="kpi-label">Filtro de Dominância (Treino)</div>
        <div class="kpi-val">{{ kpi.pareto_free_count }} / {{ kpi.total_trios }} trios</div>
        <div class="kpi-sub">{{ kpi.dominated_pct }} descartados por serem dominados · {{ kpi.pareto_3d_count }} na Fronteira 3D estrita</div>
      </div>
      <div class="kpi-card green">
        <div class="kpi-label">Campeão Financeiro (Teste 2016)</div>
        <div class="kpi-val">{{ kpi.best_free_net }}</div>
        <div class="kpi-sub">{{ kpi.best_free_trio }} · FPR {{ kpi.best_free_fpr }} | FNR {{ kpi.best_free_fnr }}</div>
      </div>
      <div class="kpi-card purple">
        <div class="kpi-label">Campeão Estritamente 3D (Teste 2016)</div>
        <div class="kpi-val">{{ kpi.best_3d_net }}</div>
        <div class="kpi-sub">{{ kpi.best_3d_trio }} · FPR {{ kpi.best_3d_fpr }} | FNR {{ kpi.best_3d_fnr }}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Ganho vs P95 Isolado (Teste 2016)</div>
        <div class="kpi-val">{{ kpi.gain_vs_p95 }}</div>
        <div class="kpi-sub">P95 isolado obteve {{ kpi.p95_net }} (FNR {{ kpi.p95_fnr }})</div>
      </div>
    </div>

    <div class="card">
      <h2>1. Nuvem das 3.000 Combinações & Fronteiras de Pareto</h2>
      <p class="desc">Cada ponto cinza à direita/acima é um trio dominado; a linha azul representa os trios imbatíveis da Fronteira de Pareto Livre e a linha roxa os da Fronteira Estritamente 3D.</p>
      {{ charts.cloud | safe }}
    </div>

    <div class="card">
      <h2>2. Estabilidade Temporal das Fronteiras (Validação 2015 vs Teste Out-of-Time 2016)</h2>
      <p class="desc">Verifica se os trios escolhidos no passado mantêm o equilíbrio entre Falso Positivo (FPR %) e Falso Negativo (FNR %) no futuro.</p>
      {{ charts.stability | safe }}
    </div>

    <div class="card">
      <h2>3. Superfície 2D (tx_count_24h × amount) na Validação (2015)</h2>
      <p class="desc">Visualização direta do comportamento de <code>t2</code> e <code>t3</code> ao fixar <code>t1</code> no corte do Campeão Estritamente 3D.</p>
      {{ charts.heatmap | safe }}
    </div>

    <div class="card">
      <h2>4. Comparativo Direto: Qtd. de Falsos Positivos vs Falsos Negativos</h2>
      <p class="desc">Confronto entre os 5 perfis da Fronteira de Pareto e os baselines (Árvore Rasa d=3 e Percentis P95 Isolados).</p>
      {{ charts.bars | safe }}
    </div>

    <div class="card">
      <h2>5. Perfis Recomendados da REGRA TESTE & Baselines</h2>
      <p class="desc">Perfis selecionados exclusivamente na Validação (2015) e avaliados com limiares congelados no Teste Out-of-Time (2016).</p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="th-group th-rule" colspan="3">Perfil & Regra</th>
              <th class="th-group th-val" colspan="8">Validação (2015)</th>
              <th class="th-group th-test" colspan="5">Teste Out-of-Time (2016)</th>
            </tr>
            <tr>
              <th>Perfil</th>
              <th>Técnica</th>
              <th>Expressão da Regra</th>
              <th>FP</th>
              <th>FPR</th>
              <th>FN</th>
              <th>FNR</th>
              <th>TP</th>
              <th>FP:TP</th>
              <th>US$ FN Perdido</th>
              <th>Ganho Líq.</th>
              <th>FP</th>
              <th>FPR</th>
              <th>FN</th>
              <th>FNR</th>
              <th>Ganho Líq.</th>
            </tr>
          </thead>
          <tbody>
            {% for r in profiles_fmt %}
            <tr>
              <td><strong>{{ r.label }}</strong></td>
              <td><span class="tag {{ r.tag_class }}">{{ r.tag }}</span></td>
              <td class="wrap-col"><code>{{ r.expr }}</code></td>
              <td>{{ r.val_fp }}</td>
              <td>{{ r.val_fpr }}</td>
              <td>{{ r.val_fn }}</td>
              <td>{{ r.val_fnr }}</td>
              <td>{{ r.val_tp }}</td>
              <td>{{ r.val_fptp }}</td>
              <td>{{ r.val_missed }}</td>
              <td class="{{ 'num-pos' if r.val_net_num >= 0 else 'num-neg' }}">{{ r.val_net }}</td>
              <td>{{ r.test_fp }}</td>
              <td>{{ r.test_fpr }}</td>
              <td>{{ r.test_fn }}</td>
              <td>{{ r.test_fnr }}</td>
              <td class="{{ 'num-pos' if r.test_net_num >= 0 else 'num-neg' }}">{{ r.test_net }}</td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2>6. Cardápio Completo das Fronteiras de Pareto</h2>
      <p class="desc">Todos os trios não-dominados extraídos no Treino (2012–2014) com suas respectivas métricas na Validação e no Teste.</p>
      <div class="tab-buttons">
        <button class="tab-btn active" onclick="showParetoTab('tab-free', this)">Fronteira Livre ({{ kpi.pareto_free_count }} trios)</button>
        <button class="tab-btn" onclick="showParetoTab('tab-3d', this)">Fronteira Estritamente 3D ({{ kpi.pareto_3d_count }} trios)</button>
      </div>

      {% for panel_id, rows in [('tab-free', pareto_free_fmt), ('tab-3d', pareto_3d_fmt)] %}
      <div id="{{ panel_id }}" class="tab-panel {{ 'active' if loop.first else '' }}">
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th class="th-group th-rule" colspan="5">Trio de Limiares</th>
                <th class="th-group th-val" colspan="5">Validação (2015)</th>
                <th class="th-group th-test" colspan="5">Teste Out-of-Time (2016)</th>
              </tr>
              <tr>
                <th>#</th>
                <th>t1 (MCC)</th>
                <th>MCCs</th>
                <th>t2 (tx_24h)</th>
                <th>t3 (US$)</th>
                <th>FP</th>
                <th>FPR</th>
                <th>FN</th>
                <th>FNR</th>
                <th>Ganho Líq.</th>
                <th>FP</th>
                <th>FPR</th>
                <th>FN</th>
                <th>FNR</th>
                <th>Ganho Líq.</th>
              </tr>
            </thead>
            <tbody>
              {% for p in rows %}
              <tr>
                <td><strong>{{ p.idx }}</strong></td>
                <td><code>{{ p.t1 }}</code></td>
                <td>{{ p.n_mccs }}</td>
                <td><code>≥ {{ p.t2 }}</code></td>
                <td><code>≥ US$ {{ p.t3 }}</code></td>
                <td>{{ p.val_fp }}</td>
                <td>{{ p.val_fpr }}</td>
                <td>{{ p.val_fn }}</td>
                <td>{{ p.val_fnr }}</td>
                <td class="{{ 'num-pos' if p.val_net_num >= 0 else 'num-neg' }}">{{ p.val_net }}</td>
                <td>{{ p.test_fp }}</td>
                <td>{{ p.test_fpr }}</td>
                <td>{{ p.test_fn }}</td>
                <td>{{ p.test_fnr }}</td>
                <td class="{{ 'num-pos' if p.test_net_num >= 0 else 'num-neg' }}">{{ p.test_net }}</td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
      </div>
      {% endfor %}
    </div>
  </main>

  <script>
    function showParetoTab(id, btn) {
      document.querySelectorAll('.tab-panel').forEach(el => el.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
      document.getElementById(id).classList.add('active');
      btn.classList.add('active');
    }
  </script>
</body>
</html>
"""


def _format_profile_rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for p in items:
        v, t = p["val"], p["test"]
        tag = p["tag"]
        tag_class = "tag-free" if tag == "Pareto Livre" else ("tag-3d" if tag == "Pareto 3D" else ("tag-tree" if "Árvore" in tag else "tag-p95"))
        rows.append(
            {
                "label": p["label"],
                "tag": tag,
                "tag_class": tag_class,
                "expr": p["expr"],
                "val_fp": fmt_int(v["fp"]),
                "val_fpr": fmt_pct(v["fpr_pct"], 3),
                "val_fn": fmt_int(v["fn"]),
                "val_fnr": fmt_pct(v["fnr_pct"], 2),
                "val_tp": fmt_int(v["tp"]),
                "val_fptp": fmt_fptp(v["fp_tp_ratio"]),
                "val_missed": fmt_money(v["fraud_missed_usd"]),
                "val_net": fmt_money(v["net_gain_usd"]),
                "val_net_num": v["net_gain_usd"],
                "test_fp": fmt_int(t["fp"]),
                "test_fpr": fmt_pct(t["fpr_pct"], 3),
                "test_fn": fmt_int(t["fn"]),
                "test_fnr": fmt_pct(t["fnr_pct"], 2),
                "test_net": fmt_money(t["net_gain_usd"]),
                "test_net_num": t["net_gain_usd"],
            }
        )
    return rows


def _format_pareto_rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for p in items:
        v, t = p["val"], p["test"]
        rows.append(
            {
                "idx": p["idx"],
                "t1": f"{p['t1']:.4f}",
                "n_mccs": p["n_mccs"],
                "t2": p["t2"],
                "t3": p["t3"],
                "val_fp": fmt_int(v["fp"]),
                "val_fpr": fmt_pct(v["fpr_pct"], 3),
                "val_fn": fmt_int(v["fn"]),
                "val_fnr": fmt_pct(v["fnr_pct"], 2),
                "val_net": fmt_money(v["net_gain_usd"]),
                "val_net_num": v["net_gain_usd"],
                "test_fp": fmt_int(t["fp"]),
                "test_fpr": fmt_pct(t["fpr_pct"], 3),
                "test_fn": fmt_int(t["fn"]),
                "test_fnr": fmt_pct(t["fnr_pct"], 2),
                "test_net": fmt_money(t["net_gain_usd"]),
                "test_net_num": t["net_gain_usd"],
            }
        )
    return rows


def render_html(data: dict[str, Any]) -> None:
    gm = data["grid_meta"]
    by_id = {p["id"]: p for p in data["profiles"]}
    bf = by_id["P_BEST_FREE"]
    b3 = by_id["P_BEST_3D"]
    p95 = by_id["BASE_P95"]
    gain_diff = bf["test"]["net_gain_usd"] - p95["test"]["net_gain_usd"]

    kpi = {
        "total_trios": fmt_int(gm["total_trios"]),
        "pareto_free_count": fmt_int(gm["pareto_free_count"]),
        "pareto_3d_count": fmt_int(gm["pareto_3d_count"]),
        "dominated_pct": fmt_pct(gm["dominated_pct"], 1),
        "best_free_net": fmt_money(bf["test"]["net_gain_usd"]),
        "best_free_trio": f"({bf['t1']:.4f}, ≥{bf['t2']}, ≥${bf['t3']})",
        "best_free_fpr": fmt_pct(bf["test"]["fpr_pct"], 3),
        "best_free_fnr": fmt_pct(bf["test"]["fnr_pct"], 2),
        "best_3d_net": fmt_money(b3["test"]["net_gain_usd"]),
        "best_3d_trio": f"({b3['t1']:.4f}, ≥{b3['t2']}, ≥${b3['t3']})",
        "best_3d_fpr": fmt_pct(b3["test"]["fpr_pct"], 3),
        "best_3d_fnr": fmt_pct(b3["test"]["fnr_pct"], 2),
        "gain_vs_p95": f"+{fmt_money(gain_diff)}" if gain_diff >= 0 else fmt_money(gain_diff),
        "p95_net": fmt_money(p95["test"]["net_gain_usd"]),
        "p95_fnr": fmt_pct(p95["test"]["fnr_pct"], 2),
    }

    charts = build_charts(data)
    html = Template(HTML_TEMPLATE).render(
        kpi=kpi,
        charts=charts,
        profiles_fmt=_format_profile_rows(data["profiles"]),
        pareto_free_fmt=_format_pareto_rows(data["pareto_free"]),
        pareto_3d_fmt=_format_pareto_rows(data["pareto_3d"]),
    )
    OUT_HTML.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Otimização 3D por Fronteira de Pareto da REGRA TESTE (Online).")
    parser.add_argument("--from-json", action="store_true", help="Regenera o HTML a partir de regra_teste_pareto_online.json.")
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
    gm = data["grid_meta"]
    print(f"[ok] HTML salvo em {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    print(f"[ok] Grade: {gm['n_t1']} x {gm['n_t2']} x {gm['n_t3']} = {gm['total_trios']} trios | Pareto Livre: {gm['pareto_free_count']} | Pareto 3D: {gm['pareto_3d_count']}")

    rows = []
    for p in data["profiles"]:
        v, t = p["val"], p["test"]
        rows.append(
            {
                "Perfil": p["label"],
                "Regra": p["expr"],
                "val_FP": v["fp"],
                "val_FPR%": v["fpr_pct"],
                "val_FN": v["fn"],
                "val_FNR%": v["fnr_pct"],
                "val_Net$": v["net_gain_usd"],
                "test_FP": t["fp"],
                "test_FPR%": t["fpr_pct"],
                "test_FN": t["fn"],
                "test_FNR%": t["fnr_pct"],
                "test_Net$": t["net_gain_usd"],
            }
        )
    print("\n=== Perfis Recomendados & Baselines (Val 2015 -> Teste 2016) ===")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
