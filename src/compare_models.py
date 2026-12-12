"""Fase 3: Comparação justa por canal entre Regras Duras, Random Forest e Rede Neural (MLP)."""

from __future__ import annotations

import argparse
import gc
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.discover_rules import (  # noqa: E402
    ALL_MODEL_FEATURES,
    CHANNEL_META,
    FEATURE_LABELS,
    FP_FIXED_COST_USD,
    FP_MARGIN_COST,
    PHYSICAL_ONLY_FEATURES,
    base_layout,
    fmt_fptp,
    fmt_int,
    fmt_money,
    fmt_pct,
)

REPORTS_DIR = PROJECT_ROOT / "reports"
RULES_JSON = REPORTS_DIR / "regras_candidatas_por_canal.json"
OUT_JSON = REPORTS_DIR / "fase3_comparacao_modelos.json"
OUT_HTML = REPORTS_DIR / "fase3_regras_vs_rf_vs_nn.html"

HEAVY_TAIL_FEATURES = {
    "amount",
    "amount_to_limit_ratio",
    "amount_vs_card_avg",
    "mins_since_prev_tx",
    "tx_count_15m",
    "tx_count_1h",
    "tx_count_24h",
    "amt_sum_1h",
    "amt_sum_24h",
    "errors_count_1h",
    "errors_count_24h",
    "credit_limit",
}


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


def _strip_rule_metrics(m: dict[str, Any]) -> dict[str, Any]:
    """Normaliza dicionário de métricas da Fase 2 para o mesmo schema da Fase 3."""
    total_pos = int(m["tp"]) + int(m["fn"])
    total_fraud_usd = float(m["fraud_avoided_usd"]) + float(m["fraud_missed_usd"])
    fnr_pct = m.get("fnr_pct")
    if fnr_pct is None:
        fnr_pct = round((int(m["fn"]) / total_pos * 100.0) if total_pos > 0 else 0.0, 2)
    fn_val_pct = m.get("fn_value_pct")
    if fn_val_pct is None:
        fn_val_pct = round((float(m["fraud_missed_usd"]) / total_fraud_usd * 100.0) if total_fraud_usd > 0 else 0.0, 2)
    return {
        "n": int(m["n"]),
        "tp": int(m["tp"]),
        "fp": int(m["fp"]),
        "fn": int(m["fn"]),
        "tn": int(m["tn"]),
        "fpr_pct": float(m["fpr_pct"]),
        "fnr_pct": float(fnr_pct),
        "fn_value_pct": float(fn_val_pct),
        "alert_rate_pct": float(m["alert_rate_pct"]),
        "precision_pct": float(m["precision_pct"]),
        "fp_tp_ratio": m["fp_tp_ratio"],
        "fraud_avoided_usd": float(m["fraud_avoided_usd"]),
        "fraud_missed_usd": float(m["fraud_missed_usd"]),
        "fp_volume_usd": float(m["fp_volume_usd"]),
        "fp_cost_usd": float(m["fp_cost_usd"]),
        "net_gain_usd": float(m["net_gain_usd"]),
    }


def predict_proba_chunked(model: Any, X: np.ndarray, chunk_size: int = 250_000) -> np.ndarray:
    n = len(X)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        out[start:end] = model.predict_proba(X[start:end])[:, 1]
    return out


def transform_mlp_matrix(
    X: np.ndarray,
    heavy_indices: list[int],
    scaler: StandardScaler | None = None,
    fit: bool = False,
) -> tuple[np.ndarray, StandardScaler]:
    """Aplica log1p nas caudas pesadas + StandardScaler (fit apenas no treino) + clipping."""
    Z = X.astype(np.float32, copy=True)
    if heavy_indices:
        Z[:, heavy_indices] = np.log1p(np.maximum(Z[:, heavy_indices], 0.0))
    if fit:
        scaler = StandardScaler()
        Z = scaler.fit_transform(Z)
    else:
        assert scaler is not None
        Z = scaler.transform(Z)
    Z = np.clip(Z, -10.0, 10.0).astype(np.float32)
    return Z, scaler


def bayes_prior_adjust(probs: np.ndarray, pi_true: float, pi_sample: float) -> np.ndarray:
    """Ajusta probabilidades da amostra balanceada para a taxa base real do treino."""
    p = np.clip(probs, 1e-7, 1.0 - 1e-7)
    logit = np.log(p / (1.0 - p))
    shift = math.log(pi_true / (1.0 - pi_true)) - math.log(pi_sample / (1.0 - pi_sample))
    adj = 1.0 / (1.0 + np.exp(-(logit + shift)))
    return np.clip(adj, 1e-7, 1.0 - 1e-7)


def find_threshold_for_fpr(scores: np.ndarray, y: np.ndarray, target_fpr_pct: float) -> float:
    """Encontra na validação o menor limiar cujo FPR não ultrapassa target_fpr_pct."""
    neg_scores = scores[y == 0]
    target_frac = max(0.0, min(1.0, target_fpr_pct / 100.0))
    n_neg = len(neg_scores)
    k = int(math.floor(target_frac * n_neg))
    if k <= 0:
        return float(neg_scores.max()) + 1e-6
    if k >= n_neg:
        return 0.0
    thr = float(np.partition(neg_scores, n_neg - k)[n_neg - k])
    # Se houver empates exatos em thr estourando target_frac, eleva o mínimo necessário
    while float(np.mean(neg_scores >= thr)) > target_frac + 1e-9:
        higher = neg_scores[neg_scores > thr]
        if len(higher) == 0:
            return float(neg_scores.max()) + 1e-6
        thr = float(higher.min())
    return thr


def find_optimal_net_threshold(scores: np.ndarray, y: np.ndarray, amt: np.ndarray) -> float:
    """Varre ~250 limiares candidatos na validação e escolhe o de maior Ganho Líquido."""
    q_grid = 1.0 - np.geomspace(1e-4, 0.15, 220)
    cand_thrs = np.quantile(scores, q_grid)
    pos_scores = scores[y == 1]
    if len(pos_scores) > 0:
        cand_thrs = np.concatenate([cand_thrs, np.quantile(pos_scores, np.linspace(0.05, 0.99, 40))])
    cand_thrs = np.unique(np.clip(cand_thrs, 1e-7, 1.0 - 1e-7))

    best_thr = float(cand_thrs[-1])
    best_net = -1e18
    best_fpr = 100.0
    for thr in cand_thrs:
        m = eval_mask_metrics(scores >= thr, y, amt)
        if m["net_gain_usd"] > best_net or (m["net_gain_usd"] == best_net and m["fpr_pct"] < best_fpr):
            best_net = m["net_gain_usd"]
            best_fpr = m["fpr_pct"]
            best_thr = float(thr)
    return best_thr


def extract_det_curve(y: np.ndarray, scores: np.ndarray, max_fpr_pct: float = 20.0) -> dict[str, list[float]]:
    """Extrai pontos limpos da curva FPR (%) vs FNR (%) em grid logarítmico até 20% de FPR."""
    fpr, tpr, _ = roc_curve(y, scores)
    fpr_pct = fpr * 100.0
    fnr_pct = (1.0 - tpr) * 100.0
    keep = fpr_pct <= max_fpr_pct
    fpr_sub = fpr_pct[keep]
    fnr_sub = fnr_pct[keep]
    if len(fpr_sub) == 0:
        return {"fpr_pct": [0.01, max_fpr_pct], "fnr_pct": [100.0, 0.0]}

    # Reamostra monotonicamente em grid logarítmico para manter JSON/HTML leves e suaves
    grid = np.geomspace(0.005, max_fpr_pct, 160)
    idx = np.searchsorted(fpr_sub, grid, side="right") - 1
    idx = np.clip(idx, 0, len(fpr_sub) - 1)
    # Remove duplicados consecutivos preservando forma exata da escada
    uniq_idx = np.unique(np.concatenate([[0], idx, [len(fpr_sub) - 1]]))
    return {
        "fpr_pct": [round(float(max(v, 0.005)), 4) for v in fpr_sub[uniq_idx]],
        "fnr_pct": [round(float(v), 2) for v in fnr_sub[uniq_idx]],
    }


def evaluate_channel(cfg: dict[str, Any], phase2_channel: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    key = cfg["key"]
    print(f"\n[info] Processando canal {cfg['title']}...")

    con = duckdb.connect()
    try:
        df = con.execute(f"SELECT * FROM read_parquet('{_sql_path(cfg['parquet'])}')").fetchdf()
    finally:
        con.close()

    train_mask = (df["split"] == "train").to_numpy()
    val_mask = (df["split"] == "val").to_numpy()
    test_mask = (df["split"] == "test").to_numpy()

    # Mesmo Target Encoding suavizado da Fase 2 (estritamente no treino do canal)
    train_sub = df.loc[train_mask, ["mcc", "is_fraud"]]
    base_rate_train = float(train_sub["is_fraud"].mean())
    mcc_agg = train_sub.groupby("mcc")["is_fraud"].agg(["count", "sum"])
    prior_m = 500.0
    mcc_map = ((mcc_agg["sum"] + prior_m * base_rate_train) / (mcc_agg["count"] + prior_m)).to_dict()
    df["mcc_fraud_rate_train"] = df["mcc"].map(mcc_map).fillna(base_rate_train).astype(np.float32)

    features = [f for f in ALL_MODEL_FEATURES if not (key == "online" and f in PHYSICAL_ONLY_FEATURES)]
    heavy_indices = [i for i, f in enumerate(features) if f in HEAVY_TAIL_FEATURES]

    X_train_all = df.loc[train_mask, features].to_numpy(dtype=np.float32)
    y_train_all = df.loc[train_mask, "is_fraud"].to_numpy(dtype=np.int8)

    X_val = df.loc[val_mask, features].to_numpy(dtype=np.float32)
    y_val = df.loc[val_mask, "is_fraud"].to_numpy(dtype=np.int8)
    amt_val = df.loc[val_mask, "amount"].to_numpy(dtype=np.float64)

    X_test = df.loc[test_mask, features].to_numpy(dtype=np.float32)
    y_test = df.loc[test_mask, "is_fraud"].to_numpy(dtype=np.int8)
    amt_test = df.loc[test_mask, "amount"].to_numpy(dtype=np.float64)

    del df
    gc.collect()

    rng = np.random.default_rng(42)
    pos_idx = np.where(y_train_all == 1)[0]
    neg_idx = np.where(y_train_all == 0)[0]
    pi_true = len(pos_idx) / len(y_train_all)

    # --- 1. Random Forest ---
    rf_neg_cap = min(len(neg_idx), 250_000)
    rf_neg_samp = neg_idx if len(neg_idx) == rf_neg_cap else rng.choice(neg_idx, size=rf_neg_cap, replace=False)
    rf_idx = np.concatenate([pos_idx, rf_neg_samp])
    rng.shuffle(rf_idx)

    t_rf = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=14,
        min_samples_leaf=20,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train_all[rf_idx], y_train_all[rf_idx])
    rf_val_scores = predict_proba_chunked(rf, X_val)
    rf_test_scores = predict_proba_chunked(rf, X_test)
    rf_importances = [
        {
            "feature": f,
            "label": FEATURE_LABELS.get(f, f),
            "importance_pct": round(float(imp * 100.0), 2),
        }
        for f, imp in sorted(zip(features, rf.feature_importances_), key=lambda x: x[1], reverse=True)[:10]
    ]
    print(f"  [RF] treino+scoring em {time.perf_counter() - t_rf:.1f}s (n_train={len(rf_idx):,})")

    # --- 2. Rede Neural (MLP) ---
    mlp_neg_cap = min(len(neg_idx), max(50_000, 50 * len(pos_idx)))
    mlp_neg_samp = neg_idx if len(neg_idx) == mlp_neg_cap else rng.choice(neg_idx, size=mlp_neg_cap, replace=False)
    mlp_idx = np.concatenate([pos_idx, mlp_neg_samp])
    rng.shuffle(mlp_idx)
    pi_mlp_samp = len(pos_idx) / len(mlp_idx)

    t_nn = time.perf_counter()
    X_mlp_tr, scaler = transform_mlp_matrix(X_train_all[mlp_idx], heavy_indices, fit=True)
    y_mlp_tr = y_train_all[mlp_idx]

    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        batch_size=512,
        learning_rate_init=1e-3,
        max_iter=60,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=8,
        random_state=42,
    )
    mlp.fit(X_mlp_tr, y_mlp_tr)

    X_mlp_val, _ = transform_mlp_matrix(X_val, heavy_indices, scaler=scaler, fit=False)
    X_mlp_test, _ = transform_mlp_matrix(X_test, heavy_indices, scaler=scaler, fit=False)

    nn_val_scores = bayes_prior_adjust(predict_proba_chunked(mlp, X_mlp_val), pi_true, pi_mlp_samp)
    nn_test_scores = bayes_prior_adjust(predict_proba_chunked(mlp, X_mlp_test), pi_true, pi_mlp_samp)
    print(f"  [MLP] treino+scoring em {time.perf_counter() - t_nn:.1f}s (n_train={len(mlp_idx):,}, iters={mlp.n_iter_})")

    del X_train_all, y_train_all, X_val, X_test, X_mlp_tr, X_mlp_val, X_mlp_test
    gc.collect()

    # --- 3. Baselines da Fase 2 (Regras Duras) ---
    best_single_rule = phase2_channel["rules"][0]
    or_rule_final = phase2_channel["greedy_or"][-1]
    target_fpr_pct = float(or_rule_final["val"]["fpr_pct"])

    # --- 4. Calibração de limiares na Validação e congelamento no Teste ---
    rf_thr_fpr = find_threshold_for_fpr(rf_val_scores, y_val, target_fpr_pct)
    rf_thr_net = find_optimal_net_threshold(rf_val_scores, y_val, amt_val)

    nn_thr_fpr = find_threshold_for_fpr(nn_val_scores, y_val, target_fpr_pct)
    nn_thr_net = find_optimal_net_threshold(nn_val_scores, y_val, amt_val)

    approaches = [
        {
            "id": "RULES_BEST",
            "label": f"Melhor Regra ({best_single_rule['rule_id'].split('_')[-1]})",
            "family": "Regras Duras",
            "threshold_desc": best_single_rule["expr"],
            "val": _strip_rule_metrics(best_single_rule["val"]),
            "test": _strip_rule_metrics(best_single_rule["test"]),
        },
        {
            "id": "RULES_OR",
            "label": f"Motor Regras OR ({or_rule_final['step']} regra{'s' if or_rule_final['step'] > 1 else ''})",
            "family": "Regras Duras",
            "threshold_desc": " OR ".join(g["added_rule_id"].split("_")[-1] for g in phase2_channel["greedy_or"]),
            "val": _strip_rule_metrics(or_rule_final["val"]),
            "test": _strip_rule_metrics(or_rule_final["test"]),
        },
        {
            "id": "RF_FPR",
            "label": "Random Forest (FPR Pareado)",
            "family": "Random Forest",
            "threshold_desc": f"prob >= {rf_thr_fpr:.4f}",
            "val": eval_mask_metrics(rf_val_scores >= rf_thr_fpr, y_val, amt_val),
            "test": eval_mask_metrics(rf_test_scores >= rf_thr_fpr, y_test, amt_test),
        },
        {
            "id": "NN_FPR",
            "label": "Rede Neural MLP (FPR Pareado)",
            "family": "Rede Neural",
            "threshold_desc": f"prob >= {nn_thr_fpr:.4f}",
            "val": eval_mask_metrics(nn_val_scores >= nn_thr_fpr, y_val, amt_val),
            "test": eval_mask_metrics(nn_test_scores >= nn_thr_fpr, y_test, amt_test),
        },
        {
            "id": "RF_NET",
            "label": "Random Forest (Ótimo $)",
            "family": "Random Forest",
            "threshold_desc": f"prob >= {rf_thr_net:.4f}",
            "val": eval_mask_metrics(rf_val_scores >= rf_thr_net, y_val, amt_val),
            "test": eval_mask_metrics(rf_test_scores >= rf_thr_net, y_test, amt_test),
        },
        {
            "id": "NN_NET",
            "label": "Rede Neural MLP (Ótimo $)",
            "family": "Rede Neural",
            "threshold_desc": f"prob >= {nn_thr_net:.4f}",
            "val": eval_mask_metrics(nn_val_scores >= nn_thr_net, y_val, amt_val),
            "test": eval_mask_metrics(nn_test_scores >= nn_thr_net, y_test, amt_test),
        },
    ]

    ranking_diag = {
        "rf": {
            "val_roc_auc": round(float(roc_auc_score(y_val, rf_val_scores)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, rf_test_scores)), 4),
            "val_pr_auc": round(float(average_precision_score(y_val, rf_val_scores)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, rf_test_scores)), 4),
        },
        "nn": {
            "val_roc_auc": round(float(roc_auc_score(y_val, nn_val_scores)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, nn_test_scores)), 4),
            "val_pr_auc": round(float(average_precision_score(y_val, nn_val_scores)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, nn_test_scores)), 4),
        },
    }

    curves = {
        "rf_val": extract_det_curve(y_val, rf_val_scores),
        "rf_test": extract_det_curve(y_test, rf_test_scores),
        "nn_val": extract_det_curve(y_val, nn_val_scores),
        "nn_test": extract_det_curve(y_test, nn_test_scores),
    }

    top5_rules = [
        {
            "rule_id": r["rule_id"],
            "expr": r["expr"],
            "val": _strip_rule_metrics(r["val"]),
            "test": _strip_rule_metrics(r["test"]),
        }
        for r in phase2_channel["rules"][:5]
    ]

    print(f"[ok] {cfg['title']} finalizado em {time.perf_counter() - t0:.1f}s")
    return {
        "key": key,
        "title": cfg["title"],
        "split_note": phase2_channel["split_note"],
        "drift_note": phase2_channel["drift_note"],
        "summary": phase2_channel["summary"],
        "ranking_diag": ranking_diag,
        "approaches": approaches,
        "top5_rules": top5_rules,
        "curves": curves,
        "rf_importances": rf_importances,
    }


def build_channel_charts(ch: dict[str, Any]) -> dict[str, str]:
    key = ch["key"]
    curves = ch["curves"]
    approaches = ch["approaches"]
    by_id = {a["id"]: a for a in approaches}

    all_fprs = (
        curves["rf_val"]["fpr_pct"]
        + curves["rf_test"]["fpr_pct"]
        + curves["nn_val"]["fpr_pct"]
        + curves["nn_test"]["fpr_pct"]
        + [a[sk]["fpr_pct"] for a in approaches for sk in ("val", "test")]
    )
    max_fpr = max(all_fprs + [2.0])
    x_log_min = math.log10(0.005)
    x_log_max = math.log10(min(22.0, max(max_fpr * 1.35, 3.0)))

    # 1. Curvas DET (FPR % em log vs FNR %) — Validação | Teste Out-of-Time
    fig_det = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=("Validação", "Teste Out-of-Time"),
        horizontal_spacing=0.07,
    )

    for col_idx, sk in [(1, "val"), (2, "test")]:
        fig_det.add_shape(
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
        # Curvas RF e MLP
        fig_det.add_trace(
            go.Scatter(
                x=curves[f"rf_{sk}"]["fpr_pct"],
                y=curves[f"rf_{sk}"]["fnr_pct"],
                mode="lines",
                name="Random Forest (curva)",
                legendgroup="rf_line",
                showlegend=(col_idx == 1),
                line={"color": "#2563eb", "width": 3},
                hovertemplate="Random Forest<br>FPR: %{x:.3f}% | FNR: %{y:.2f}%<extra></extra>",
            ),
            row=1,
            col=col_idx,
        )
        fig_det.add_trace(
            go.Scatter(
                x=curves[f"nn_{sk}"]["fpr_pct"],
                y=curves[f"nn_{sk}"]["fnr_pct"],
                mode="lines",
                name="Rede Neural MLP (curva)",
                legendgroup="nn_line",
                showlegend=(col_idx == 1),
                line={"color": "#7c3aed", "width": 3, "dash": "dash"},
                hovertemplate="Rede Neural MLP<br>FPR: %{x:.3f}% | FNR: %{y:.2f}%<extra></extra>",
            ),
            row=1,
            col=col_idx,
        )
        # Top 5 regras individuais (contexto discreto)
        fig_det.add_trace(
            go.Scatter(
                x=[max(r[sk]["fpr_pct"], 0.005) for r in ch["top5_rules"]],
                y=[r[sk]["fnr_pct"] for r in ch["top5_rules"]],
                mode="markers",
                name="Top 5 Regras Individuais",
                legendgroup="top5_rules",
                showlegend=(col_idx == 1),
                marker={"size": 9, "color": "#64748b", "symbol": "circle-open", "line": {"width": 2}},
                hovertext=[
                    f"<b>{r['rule_id']}</b><br>{r['expr']}<br>FP: {fmt_int(r[sk]['fp'])} ({r[sk]['fpr_pct']:.3f}%) | FN: {fmt_int(r[sk]['fn'])} ({r[sk]['fnr_pct']:.2f}%)<br>Ganho Líq.: {fmt_money(r[sk]['net_gain_usd'])}"
                    for r in ch["top5_rules"]
                ],
                hoverinfo="text",
            ),
            row=1,
            col=col_idx,
        )
        # Pontos de operação principais
        op_markers = [
            ("RULES_OR", "Motor Regras OR", "#f59e0b", "star", 15),
            ("RF_NET", "RF (Ótimo $)", "#1d4ed8", "diamond", 12),
            ("NN_NET", "MLP (Ótimo $)", "#6d28d9", "square", 11),
        ]
        for aid, alabel, acolor, asym, asize in op_markers:
            a = by_id[aid]
            m = a[sk]
            fig_det.add_trace(
                go.Scatter(
                    x=[max(m["fpr_pct"], 0.005)],
                    y=[m["fnr_pct"]],
                    mode="markers",
                    name=alabel,
                    legendgroup=aid,
                    showlegend=(col_idx == 1),
                    marker={"size": asize, "color": acolor, "symbol": asym, "line": {"width": 1.2, "color": "#ffffff"}},
                    hovertext=[
                        f"<b>{a['label']}</b><br>FP: {fmt_int(m['fp'])} ({m['fpr_pct']:.3f}%) | FN: {fmt_int(m['fn'])} ({m['fnr_pct']:.2f}%)<br>Ganho Líquido: {fmt_money(m['net_gain_usd'])}"
                    ],
                    hoverinfo="text",
                ),
                row=1,
                col=col_idx,
            )

    fig_det.update_layout(
        **base_layout(470, {"l": 65, "r": 25, "t": 100, "b": 55}, title="Curva FPR (%) vs FNR (%) — Regras Duras vs Random Forest vs Rede Neural"),
        legend={"orientation": "h", "y": 1.15, "x": 0.5, "xanchor": "center"},
    )
    fig_det.update_xaxes(
        type="log",
        range=[x_log_min, x_log_max],
        tickvals=[0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0],
        ticktext=["0,005%", "0,01%", "0,05%", "0,1%", "0,25%", "0,5%", "1%", "2,5%", "5%", "10%", "20%"],
        title_text="Taxa de Falso Positivo — FPR (%) em escala log",
    )
    fig_det.update_yaxes(range=[-5, 106], ticksuffix="%")
    fig_det.update_yaxes(title_text="Taxa de Falso Negativo — FNR (%)", row=1, col=1)

    # 2. Barras Horizontais: Qtd. FP vs Qtd. FN (5 abordagens principais)
    cmp_ids = ["RULES_OR", "RF_FPR", "NN_FPR", "RF_NET", "NN_NET"]
    cmp_list = [by_id[i] for i in reversed(cmp_ids)]
    y_lbls = [a["label"] for a in cmp_list]
    max_val_cnt = max([max(a["val"]["fp"], a["val"]["fn"]) for a in cmp_list] + [1])
    max_test_cnt = max([max(a["test"]["fp"], a["test"]["fn"]) for a in cmp_list] + [1])

    fig_fpfn = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=("Validação — Qtd. FP vs FN", "Teste Out-of-Time — Qtd. FP vs FN"),
        horizontal_spacing=0.08,
    )
    for col_idx, sk in [(1, "val"), (2, "test")]:
        fig_fpfn.add_trace(
            go.Bar(
                name="Falsos Positivos (FP)",
                y=y_lbls,
                x=[a[sk]["fp"] for a in cmp_list],
                orientation="h",
                marker_color="#f59e0b",
                text=[fmt_int(a[sk]["fp"]) for a in cmp_list],
                textposition="outside",
                cliponaxis=False,
                customdata=[a[sk]["fpr_pct"] for a in cmp_list],
                hovertemplate="%{y}<br>FP: %{text} (FPR %{customdata:.3f}%)<extra></extra>",
                legendgroup="fp",
                showlegend=(col_idx == 1),
            ),
            row=1,
            col=col_idx,
        )
        fig_fpfn.add_trace(
            go.Bar(
                name="Falsos Negativos (FN)",
                y=y_lbls,
                x=[a[sk]["fn"] for a in cmp_list],
                orientation="h",
                marker_color="#dc2626",
                text=[fmt_int(a[sk]["fn"]) for a in cmp_list],
                textposition="outside",
                cliponaxis=False,
                customdata=[a[sk]["fnr_pct"] for a in cmp_list],
                hovertemplate="%{y}<br>FN: %{text} (FNR %{customdata:.2f}%)<extra></extra>",
                legendgroup="fn",
                showlegend=(col_idx == 1),
            ),
            row=1,
            col=col_idx,
        )
    fig_fpfn.update_layout(
        **base_layout(430, {"l": 205, "r": 35, "t": 85, "b": 42}),
        barmode="group",
        legend={"orientation": "h", "y": 1.14, "x": 0.5, "xanchor": "center"},
    )
    fig_fpfn.update_xaxes(range=[0, max_val_cnt * 1.28], row=1, col=1)
    fig_fpfn.update_xaxes(range=[0, max_test_cnt * 1.28], row=1, col=2)

    # 3. Impacto Financeiro (Ganho Líquido vs US$ FN Perdido vs US$ Custo FP)
    fig_fin = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=("Validação — Impacto Financeiro (US$)", "Teste Out-of-Time — Impacto Financeiro (US$)"),
        horizontal_spacing=0.08,
    )
    fin_vals_1 = [a["val"][k] for a in cmp_list for k in ("net_gain_usd", "fraud_missed_usd", "fp_cost_usd")]
    fin_vals_2 = [a["test"][k] for a in cmp_list for k in ("net_gain_usd", "fraud_missed_usd", "fp_cost_usd")]

    for col_idx, sk in [(1, "val"), (2, "test")]:
        for metric_key, mlabel, mcolor in [
            ("net_gain_usd", "Ganho Líquido (US$)", "#059669"),
            ("fraud_missed_usd", "US$ FN (Fraude Perdida)", "#dc2626"),
            ("fp_cost_usd", "US$ Custo FP (Fricção)", "#f59e0b"),
        ]:
            vals = [a[sk][metric_key] for a in cmp_list]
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
                    legendgroup=metric_key,
                    showlegend=(col_idx == 1),
                    hovertemplate=f"%{{y}}<br>{mlabel}: %{{text}}<extra></extra>",
                ),
                row=1,
                col=col_idx,
            )
    fig_fin.update_layout(
        **base_layout(470, {"l": 205, "r": 45, "t": 85, "b": 42}),
        barmode="group",
        legend={"orientation": "h", "y": 1.13, "x": 0.5, "xanchor": "center"},
    )
    fig_fin.update_xaxes(range=[min(0.0, min(fin_vals_1) * 1.28), max(1.0, max(fin_vals_1) * 1.32)], row=1, col=1)
    fig_fin.update_xaxes(range=[min(0.0, min(fin_vals_2) * 1.28), max(1.0, max(fin_vals_2) * 1.32)], row=1, col=2)

    # 4. Top 10 Importâncias do Random Forest
    imps = list(reversed(ch["rf_importances"]))
    max_imp = max([i["importance_pct"] for i in imps] + [1.0])
    fig_imp = go.Figure(
        go.Bar(
            y=[i["label"] for i in imps],
            x=[i["importance_pct"] for i in imps],
            orientation="h",
            marker_color="#0f766e",
            text=[f"{i['importance_pct']:.1f}%".replace(".", ",") for i in imps],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Importância RF: %{x:.2f}%<extra></extra>",
        )
    )
    fig_imp.update_layout(
        **base_layout(380, {"l": 215, "r": 45, "t": 55, "b": 40}, title="Top 10 Variáveis Mais Importantes — Random Forest"),
    )
    fig_imp.update_xaxes(range=[0, max_imp * 1.22], ticksuffix="%")

    return {
        "det": pio.to_html(fig_det, include_plotlyjs=False, full_html=False, div_id=f"chart_{key}_det", config={"responsive": True, "displaylogo": False}),
        "fp_fn": pio.to_html(fig_fpfn, include_plotlyjs=False, full_html=False, div_id=f"chart_{key}_fp_fn", config={"responsive": True, "displaylogo": False}),
        "finance": pio.to_html(fig_fin, include_plotlyjs=False, full_html=False, div_id=f"chart_{key}_finance", config={"responsive": True, "displaylogo": False}),
        "rf_imp": pio.to_html(fig_imp, include_plotlyjs=False, full_html=False, div_id=f"chart_{key}_rf_imp", config={"responsive": True, "displaylogo": False}),
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Fase 3 · Regras Duras vs Random Forest vs Rede Neural (MLP)</title>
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
    .channel-bar {
      position: sticky;
      top: 0;
      z-index: 40;
      background: rgba(255, 255, 255, 0.96);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
      padding: 12px 32px;
    }
    .tab-buttons { display: flex; gap: 10px; flex-wrap: wrap; max-width: 1440px; margin: 0 auto; align-items: center; }
    .tab-btn {
      border: 1px solid var(--border);
      background: #f8fafc;
      color: var(--slate-600);
      font-weight: 700;
      font-size: 14px;
      padding: 9px 18px;
      border-radius: 10px;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .tab-btn.active { background: var(--slate-900); color: #ffffff; border-color: var(--slate-900); }
    main { max-width: 1440px; margin: 24px auto 48px; padding: 0 24px; }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .info-banner {
      background: #eff6ff;
      border: 1px solid #bfdbfe;
      border-left: 4px solid var(--blue);
      border-radius: 10px;
      padding: 14px 18px;
      margin-bottom: 18px;
      font-size: 13px;
    }
    .info-banner strong { color: #1e3a8a; }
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
    .kpi-card.win { border-top: 3px solid var(--emerald); }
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
    .table-wrap { overflow-x: auto; }
    .plotly-graph-div { width: 100% !important; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }
    th { background: #f8fafc; color: var(--slate-600); font-weight: 700; font-size: 11px; text-transform: uppercase; }
    th.th-group { text-align: center; font-size: 11px; letter-spacing: 0.04em; border-bottom: 2px solid var(--border); }
    th.th-val { background: #eff6ff; color: #1e40af; }
    th.th-test { background: #fef2f2; color: #991b1b; }
    th.th-rule { background: #f1f5f9; color: #334155; }
    tbody tr:nth-child(even) td { background: #fcfdff; }
    tbody tr:hover td { background: #f1f5f9; }
    td.wrap-col { white-space: normal; min-width: 210px; }
    code { background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 11.5px; color: #0f172a; }
    .tag { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
    .tag-rules { background: #fef3c7; color: #92400e; }
    .tag-rf { background: #dbeafe; color: #1e40af; }
    .tag-nn { background: #ede9fe; color: #5b21b6; }
    .num-pos { color: #059669; font-weight: 700; }
    .num-neg { color: #dc2626; font-weight: 700; }
    .cost-note {
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 16px;
      font-size: 12.5px;
      color: var(--slate-600);
      margin-bottom: 20px;
    }
  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <div class="badge">FASE 3 · BATALHA POR CANAL (REGRAS DURAS vs RANDOM FOREST vs REDE NEURAL)</div>
      <h1>Regras Duras vs Random Forest vs Rede Neural (MLP) — Análise FP vs FN</h1>
      <p class="subtitle">Comparação justa dentro do mesmo canal, com calibração de limiares exclusivamente na Validação e congelamento no Teste Out-of-Time.</p>
    </div>
  </header>

  <div class="channel-bar">
    <div class="tab-buttons">
      {% for ch in channels %}
      <button class="tab-btn {{ 'active' if loop.first else '' }}" onclick="switchChannel('panel-{{ ch.key }}', this)">
        {{ ch.title }}
      </button>
      {% endfor %}
    </div>
  </div>

  <main>
    <div class="cost-note">
      <strong>Como a comparação é feita:</strong>
      <strong>1) FPR Pareado:</strong> calibra Random Forest e Rede Neural na Validação para gerar no máximo a mesma taxa de Falso Positivo do Motor de Regras OR, medindo quem deixa passar menos Falsos Negativos (FN). ·
      <strong>2) Ótimo Financeiro ($):</strong> calibra o limiar de maior Ganho Líquido na Validação (<code>FN = 100% valor</code>; <code>FP = 2% valor + US$ 2,00</code>).
    </div>

    {% for ch in channels %}
    <div id="panel-{{ ch.key }}" class="tab-panel {{ 'active' if loop.first else '' }}">
      <div class="info-banner">
        <strong>Contexto Temporal ({{ ch.title }}):</strong> {{ ch.split_note }}<br/>
        <strong>Poder de Ordenação (Teste Out-of-Time):</strong>
        Random Forest ROC-AUC <strong>{{ ch.diag.rf_test_auc }}</strong> (PR-AUC {{ ch.diag.rf_test_pr }}) ·
        Rede Neural MLP ROC-AUC <strong>{{ ch.diag.nn_test_auc }}</strong> (PR-AUC {{ ch.diag.nn_test_pr }}).
        {{ ch.drift_note }}
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Motor Regras OR (Teste)</div>
          <div class="kpi-val">{{ ch.kpis.rules_net }}</div>
          <div class="kpi-sub">FPR {{ ch.kpis.rules_fpr }} ({{ ch.kpis.rules_fp }} FP) · FNR {{ ch.kpis.rules_fnr }} ({{ ch.kpis.rules_fn }} FN)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Random Forest · Ótimo $ (Teste)</div>
          <div class="kpi-val">{{ ch.kpis.rf_net }}</div>
          <div class="kpi-sub">FPR {{ ch.kpis.rf_fpr }} ({{ ch.kpis.rf_fp }} FP) · FNR {{ ch.kpis.rf_fnr }} ({{ ch.kpis.rf_fn }} FN)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Rede Neural MLP · Ótimo $ (Teste)</div>
          <div class="kpi-val">{{ ch.kpis.nn_net }}</div>
          <div class="kpi-sub">FPR {{ ch.kpis.nn_fpr }} ({{ ch.kpis.nn_fp }} FP) · FNR {{ ch.kpis.nn_fnr }} ({{ ch.kpis.nn_fn }} FN)</div>
        </div>
        <div class="kpi-card win">
          <div class="kpi-label">Vencedor no Teste Out-of-Time</div>
          <div class="kpi-val">{{ ch.kpis.winner_label }}</div>
          <div class="kpi-sub">{{ ch.kpis.winner_sub }}</div>
        </div>
      </div>

      <div class="card">
        <h2>1. Curvas Trade-off Direto: Falso Positivo (FPR %) vs Falso Negativo (FNR %)</h2>
        <p class="desc">Eixo X em escala logarítmica; região verde indica a Zona Ideal (FPR ≤ 0,5% e FNR ≤ 25%). Quanto mais próxima do canto inferior esquerdo, melhor a abordagem.</p>
        {{ ch.charts.det | safe }}
      </div>

      <div class="card">
        <h2>2. Comparativo Direto de Erros: Qtd. de Falsos Positivos vs Falsos Negativos</h2>
        <p class="desc">Confronto direto em quantidade absoluta de alertas indevidos (FP) e fraudes perdidas (FN) na Validação e no Teste Out-of-Time.</p>
        {{ ch.charts.fp_fn | safe }}
      </div>

      <div class="card">
        <h2>3. Impacto Financeiro Líquido e Custos (US$)</h2>
        <p class="desc">Comparação entre Ganho Líquido (verde), perda com Falsos Negativos (vermelho) e custo de fricção dos Falsos Positivos (laranja).</p>
        {{ ch.charts.finance | safe }}
      </div>

      <div class="card">
        <h2>4. Tabela Completa: Regras Duras vs Random Forest vs Rede Neural (MLP)</h2>
        <p class="desc">Métricas exatas na Validação (onde os limiares foram escolhidos) e no Teste Out-of-Time (limiares congelados).</p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th class="th-group th-rule" colspan="3">Abordagem & Limiar</th>
                <th class="th-group th-val" colspan="9">Validação (Calibração)</th>
                <th class="th-group th-test" colspan="5">Teste Out-of-Time</th>
              </tr>
              <tr>
                <th>Abordagem</th>
                <th>Família</th>
                <th>Limiar / Regra</th>
                <th>FP</th>
                <th>FPR</th>
                <th>FN</th>
                <th>FNR</th>
                <th>TP</th>
                <th>FP:TP</th>
                <th>US$ FN Perdido</th>
                <th>US$ Custo FP</th>
                <th>Ganho Líq.</th>
                <th>FP</th>
                <th>FPR</th>
                <th>FN</th>
                <th>FNR</th>
                <th>Ganho Líq.</th>
              </tr>
            </thead>
            <tbody>
              {% for r in ch.rows_fmt %}
              <tr>
                <td><strong>{{ r.label }}</strong></td>
                <td><span class="tag {{ r.tag_class }}">{{ r.family }}</span></td>
                <td class="wrap-col"><code>{{ r.threshold_desc }}</code></td>
                <td>{{ r.val_fp }}</td>
                <td>{{ r.val_fpr }}</td>
                <td>{{ r.val_fn }}</td>
                <td>{{ r.val_fnr }}</td>
                <td>{{ r.val_tp }}</td>
                <td>{{ r.val_fptp }}</td>
                <td>{{ r.val_missed }}</td>
                <td>{{ r.val_fp_cost }}</td>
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
        <h2>5. Variáveis Mais Importantes no Random Forest</h2>
        <p class="desc">Top 10 atributos que mais contribuíram para as decisões das 150 árvores no treino do canal.</p>
        {{ ch.charts.rf_imp | safe }}
      </div>
    </div>
    {% endfor %}
  </main>

  <script>
    function switchChannel(panelId, btn) {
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


def format_for_html(channels_raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for ch in channels_raw:
        by_id = {a["id"]: a for a in ch["approaches"]}
        r_or = by_id["RULES_OR"]
        rf_n = by_id["RF_NET"]
        nn_n = by_id["NN_NET"]

        winner = max(ch["approaches"], key=lambda a: a["test"]["net_gain_usd"])
        delta_vs_rules = winner["test"]["net_gain_usd"] - r_or["test"]["net_gain_usd"]
        if winner["id"] in {"RULES_OR", "RULES_BEST"}:
            winner_sub = f"Ganho Líq. {fmt_money(winner['test']['net_gain_usd'])} · FNR {fmt_pct(winner['test']['fnr_pct'], 2)}"
        else:
            winner_sub = f"Ganho Líq. {fmt_money(winner['test']['net_gain_usd'])} (+{fmt_money(delta_vs_rules)} vs Regras OR)"

        rows_fmt = []
        for a in ch["approaches"]:
            fam = a["family"]
            tag_class = "tag-rules" if fam == "Regras Duras" else ("tag-rf" if fam == "Random Forest" else "tag-nn")
            v, t = a["val"], a["test"]
            rows_fmt.append(
                {
                    "label": a["label"],
                    "family": fam,
                    "tag_class": tag_class,
                    "threshold_desc": a["threshold_desc"],
                    "val_fp": fmt_int(v["fp"]),
                    "val_fpr": fmt_pct(v["fpr_pct"], 3),
                    "val_fn": fmt_int(v["fn"]),
                    "val_fnr": fmt_pct(v["fnr_pct"], 2),
                    "val_tp": fmt_int(v["tp"]),
                    "val_fptp": fmt_fptp(v["fp_tp_ratio"]),
                    "val_missed": fmt_money(v["fraud_missed_usd"]),
                    "val_fp_cost": fmt_money(v["fp_cost_usd"]),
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

        d = ch["ranking_diag"]
        formatted.append(
            {
                "key": ch["key"],
                "title": ch["title"],
                "split_note": ch["split_note"],
                "drift_note": ch["drift_note"],
                "diag": {
                    "rf_test_auc": f"{d['rf']['test_roc_auc']:.4f}".replace(".", ","),
                    "rf_test_pr": f"{d['rf']['test_pr_auc']:.4f}".replace(".", ","),
                    "nn_test_auc": f"{d['nn']['test_roc_auc']:.4f}".replace(".", ","),
                    "nn_test_pr": f"{d['nn']['test_pr_auc']:.4f}".replace(".", ","),
                },
                "kpis": {
                    "rules_net": fmt_money(r_or["test"]["net_gain_usd"]),
                    "rules_fpr": fmt_pct(r_or["test"]["fpr_pct"], 3),
                    "rules_fp": fmt_int(r_or["test"]["fp"]),
                    "rules_fnr": fmt_pct(r_or["test"]["fnr_pct"], 2),
                    "rules_fn": fmt_int(r_or["test"]["fn"]),
                    "rf_net": fmt_money(rf_n["test"]["net_gain_usd"]),
                    "rf_fpr": fmt_pct(rf_n["test"]["fpr_pct"], 3),
                    "rf_fp": fmt_int(rf_n["test"]["fp"]),
                    "rf_fnr": fmt_pct(rf_n["test"]["fnr_pct"], 2),
                    "rf_fn": fmt_int(rf_n["test"]["fn"]),
                    "nn_net": fmt_money(nn_n["test"]["net_gain_usd"]),
                    "nn_fpr": fmt_pct(nn_n["test"]["fpr_pct"], 3),
                    "nn_fp": fmt_int(nn_n["test"]["fp"]),
                    "nn_fnr": fmt_pct(nn_n["test"]["fnr_pct"], 2),
                    "nn_fn": fmt_int(nn_n["test"]["fn"]),
                    "winner_label": winner["label"],
                    "winner_sub": winner_sub,
                },
                "charts": build_channel_charts(ch),
                "rows_fmt": rows_fmt,
            }
        )
    return formatted


def main() -> None:
    parser = argparse.ArgumentParser(description="Compara Regras Duras vs Random Forest vs Rede Neural (MLP) por canal.")
    parser.add_argument("--from-json", action="store_true", help="Regenera o HTML a partir de fase3_comparacao_modelos.json.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.from_json:
        if not OUT_JSON.exists():
            raise FileNotFoundError(f"JSON não encontrado: {OUT_JSON}")
        channels_raw = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        if not RULES_JSON.exists():
            raise FileNotFoundError(f"Execute discover_rules.py antes: {RULES_JSON} não encontrado.")
        phase2_list = json.loads(RULES_JSON.read_text(encoding="utf-8"))
        phase2_by_key = {c["key"]: c for c in phase2_list}
        channels_raw = [evaluate_channel(cfg, phase2_by_key[cfg["key"]]) for cfg in CHANNEL_META]
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(channels_raw, indent=2, ensure_ascii=False), encoding="utf-8")

    channels_view = format_for_html(channels_raw)
    html = Template(HTML_TEMPLATE).render(channels=channels_view)
    OUT_HTML.write_text(html, encoding="utf-8")

    print(f"\n[ok] HTML salvo em {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    print(f"[ok] JSON salvo em {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)")
    print(f"[ok] Concluído em {time.perf_counter() - t0:.1f}s")

    for ch in channels_raw:
        d = ch["ranking_diag"]
        print(f"\n================ {ch['title']} ================")
        print(
            f"ROC-AUC Teste: RF={d['rf']['test_roc_auc']:.4f} (PR-AUC={d['rf']['test_pr_auc']:.4f}) | "
            f"MLP={d['nn']['test_roc_auc']:.4f} (PR-AUC={d['nn']['test_pr_auc']:.4f})"
        )
        rows = []
        for a in ch["approaches"]:
            v, t = a["val"], a["test"]
            rows.append(
                {
                    "Abordagem": a["label"],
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
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
