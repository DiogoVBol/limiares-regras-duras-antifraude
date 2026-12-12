"""Descoberta de regras via Árvores Rasas, ranqueamento de variáveis e impacto FP vs FN por canal."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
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
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUT_HTML = REPORTS_DIR / "fase2_variaveis_e_regras_por_canal.html"
OUT_JSON = REPORTS_DIR / "regras_candidatas_por_canal.json"

FP_MARGIN_COST = 0.02
FP_FIXED_COST_USD = 2.0

BINARY_FEATURES = {
    "is_new_max_30tx",
    "is_international",
    "is_other_us_state",
    "is_night_tx",
    "is_new_state_for_user",
    "is_new_mcc_for_user",
    "is_new_merchant_for_user",
    "state_changed_6h",
    "has_chip_flag",
}

PHYSICAL_ONLY_FEATURES = {
    "is_international",
    "is_other_us_state",
    "is_new_state_for_user",
    "state_changed_6h",
}

ALL_MODEL_FEATURES = [
    "amount",
    "amount_to_limit_ratio",
    "amount_vs_card_avg",
    "amount_zscore_card",
    "is_new_max_30tx",
    "mins_since_prev_tx",
    "tx_count_15m",
    "tx_count_1h",
    "tx_count_24h",
    "amt_sum_1h",
    "amt_sum_24h",
    "is_international",
    "is_other_us_state",
    "is_night_tx",
    "hour",
    "is_new_state_for_user",
    "is_new_mcc_for_user",
    "is_new_merchant_for_user",
    "state_changed_6h",
    "errors_count_1h",
    "errors_count_24h",
    "credit_limit",
    "fico_score",
    "has_chip_flag",
    "mcc_fraud_rate_train",
]

FEATURE_LABELS: dict[str, str] = {
    "amount": "Valor da Compra (US$)",
    "amount_to_limit_ratio": "Razão Valor / Limite",
    "amount_vs_card_avg": "Valor / Média 30 tx Cartão",
    "amount_zscore_card": "Z-Score Valor (30 tx Cartão)",
    "is_new_max_30tx": "Novo Máximo (30 tx)",
    "mins_since_prev_tx": "Minutos Desde Última Tx",
    "tx_count_15m": "Qtd. Tx (15 min)",
    "tx_count_1h": "Qtd. Tx (1 hora)",
    "tx_count_24h": "Qtd. Tx (24 horas)",
    "amt_sum_1h": "Soma Valor (1 hora)",
    "amt_sum_24h": "Soma Valor (24 horas)",
    "is_international": "Transação Internacional",
    "is_other_us_state": "Outro Estado (EUA)",
    "is_night_tx": "Madrugada (00h–05h)",
    "hour": "Hora do Dia",
    "is_new_state_for_user": "Estado Inédito (Cliente)",
    "is_new_mcc_for_user": "MCC Inédito (Cliente)",
    "is_new_merchant_for_user": "Lojista Inédito (Cliente)",
    "state_changed_6h": "Troca Estado Físico ≤ 6h",
    "errors_count_1h": "Erros Anteriores (1 hora)",
    "errors_count_24h": "Erros Anteriores (24 horas)",
    "credit_limit": "Limite do Cartão (US$)",
    "fico_score": "FICO Score",
    "has_chip_flag": "Cartão Tem Chip",
    "mcc_fraud_rate_train": "Taxa Histórica MCC (Treino)",
}

CHANNEL_META = [
    {
        "key": "online",
        "title": "Online Transaction",
        "parquet": PROCESSED_DIR / "features_online.parquet",
        "split_note": "Treino: 2012–2014 | Validação: 2015 | Teste Out-of-Time: 2016 (janela escolhida porque 2017 e 2019 têm 0 fraudes online na base IBM).",
        "drift_note": "No canal Online as fraudes são concentradas em ondas intensas (2012–2016), com ausência de fraudes físicas/geográficas presenciais.",
    },
    {
        "key": "chip",
        "title": "Chip Transaction",
        "parquet": PROCESSED_DIR / "features_chip.parquet",
        "split_note": "Treino: 2015–2017 | Validação: 2018 | Teste Out-of-Time: 2019 (canal EMV inicia em 2015).",
        "drift_note": "Forte concept drift entre 2015–2016 (fraude doméstica) e 2017–2019 (migração quase total para compras internacionais).",
    },
    {
        "key": "swipe",
        "title": "Swipe Transaction",
        "parquet": PROCESSED_DIR / "features_swipe.parquet",
        "split_note": "Treino: 2015–2017 | Validação: 2018 | Teste Out-of-Time: 2019 (período pós-adoção do chip).",
        "drift_note": "Também apresenta migração de fraudes domésticas (2015–2016) para transações internacionais (2017–2019), exigindo validação temporal rigorosa.",
    },
]


@dataclass(frozen=True)
class Condition:
    feature: str
    op: str  # ">", ">=", "<=", "<", "=="
    threshold: float


def _sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def clean_threshold(feature: str, val: float) -> float:
    if feature in BINARY_FEATURES:
        return 1.0 if val >= 0.5 else 0.0
    if feature in {"hour", "tx_count_15m", "tx_count_1h", "tx_count_24h", "errors_count_1h", "errors_count_24h"}:
        return float(round(val, 2))
    if abs(val) < 0.01:
        return float(round(val, 5))
    if abs(val) < 1.0:
        return float(round(val, 4))
    if abs(val) < 10.0:
        return float(round(val, 2))
    return float(round(val, 1))


def format_condition(cond: Condition) -> str:
    f = cond.feature
    if f in BINARY_FEATURES:
        if cond.op in {">", ">="} and cond.threshold >= 0.5:
            return f"{f} == 1"
        if cond.op in {"<=", "<"} and cond.threshold < 0.5:
            return f"{f} == 0"
        if cond.op == "==":
            return f"{f} == {int(round(cond.threshold))}"
    thr = clean_threshold(f, cond.threshold)
    if thr == int(thr):
        return f"{f} {cond.op} {int(thr)}"
    return f"{f} {cond.op} {thr:g}"


def format_rule_expr(conditions: list[Condition]) -> str:
    return " AND ".join(format_condition(c) for c in conditions)


def simplify_conditions(conditions: list[Condition]) -> list[Condition]:
    """Combina restrições redundantes na mesma variável (ex.: amount > 50 e amount > 120 -> amount > 120)."""
    lower: dict[str, tuple[str, float]] = {}
    upper: dict[str, tuple[str, float]] = {}
    exact: dict[str, float] = {}

    for c in conditions:
        if c.feature in BINARY_FEATURES:
            val = 1.0 if (c.op in {">", ">="} and c.threshold >= 0.5) or (c.op == "==" and c.threshold >= 0.5) else 0.0
            if c.feature in exact and exact[c.feature] != val:
                return []
            exact[c.feature] = val
        elif c.op in {">", ">="}:
            prev = lower.get(c.feature)
            if prev is None or c.threshold > prev[1] or (c.threshold == prev[1] and c.op == ">"):
                lower[c.feature] = (c.op, c.threshold)
        elif c.op in {"<=", "<"}:
            prev = upper.get(c.feature)
            if prev is None or c.threshold < prev[1] or (c.threshold == prev[1] and c.op == "<"):
                upper[c.feature] = (c.op, c.threshold)
        elif c.op == "==":
            exact[c.feature] = c.threshold

    out: list[Condition] = []
    seen = set()
    for c in conditions:
        f = c.feature
        if f in exact and ("eq", f) not in seen:
            out.append(Condition(f, "==", exact[f]))
            seen.add(("eq", f))
        elif f in lower and f in upper:
            if lower[f][1] >= upper[f][1]:
                return []
            if ("lo", f) not in seen:
                out.append(Condition(f, lower[f][0], clean_threshold(f, lower[f][1])))
                seen.add(("lo", f))
            if ("hi", f) not in seen:
                out.append(Condition(f, upper[f][0], clean_threshold(f, upper[f][1])))
                seen.add(("hi", f))
        elif f in lower and ("lo", f) not in seen:
            out.append(Condition(f, lower[f][0], clean_threshold(f, lower[f][1])))
            seen.add(("lo", f))
        elif f in upper and ("hi", f) not in seen:
            out.append(Condition(f, upper[f][0], clean_threshold(f, upper[f][1])))
            seen.add(("hi", f))
    return out


def eval_conditions_mask(df: pd.DataFrame, conditions: list[Condition]) -> np.ndarray:
    mask = np.ones(len(df), dtype=bool)
    for c in conditions:
        vals = df[c.feature].to_numpy()
        if c.op == ">":
            mask &= vals > c.threshold
        elif c.op == ">=":
            mask &= vals >= c.threshold
        elif c.op == "<=":
            mask &= vals <= c.threshold
        elif c.op == "<":
            mask &= vals < c.threshold
        elif c.op == "==":
            mask &= vals == c.threshold
    return mask


def compute_metrics(mask: np.ndarray, y: np.ndarray, amt: np.ndarray) -> dict[str, Any]:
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

    recall_pct = (tp / total_pos * 100.0) if total_pos > 0 else 0.0
    fnr_pct = (fn / total_pos * 100.0) if total_pos > 0 else 0.0
    fraud_avoided_usd = float(amt[tp_mask].sum())
    fraud_missed_usd = float(amt[fn_mask].sum())
    fp_volume_usd = float(amt[fp_mask].sum())
    value_recall_pct = (fraud_avoided_usd / total_fraud_usd * 100.0) if total_fraud_usd > 0 else 0.0
    fn_value_pct = (fraud_missed_usd / total_fraud_usd * 100.0) if total_fraud_usd > 0 else 0.0
    fpr_pct = (fp / total_neg * 100.0) if total_neg > 0 else 0.0
    alert_rate_pct = ((tp + fp) / n * 100.0) if n > 0 else 0.0
    precision_pct = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    fp_tp_ratio = (fp / tp) if tp > 0 else None

    fp_cost_usd = FP_MARGIN_COST * fp_volume_usd + FP_FIXED_COST_USD * fp
    net_gain_usd = fraud_avoided_usd - fp_cost_usd

    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall_pct": round(recall_pct, 2),
        "fnr_pct": round(fnr_pct, 2),
        "value_recall_pct": round(value_recall_pct, 2),
        "fn_value_pct": round(fn_value_pct, 2),
        "fpr_pct": round(fpr_pct, 4),
        "alert_rate_pct": round(alert_rate_pct, 4),
        "precision_pct": round(precision_pct, 2),
        "fp_tp_ratio": round(fp_tp_ratio, 2) if fp_tp_ratio is not None else None,
        "fraud_avoided_usd": round(fraud_avoided_usd, 2),
        "fraud_missed_usd": round(fraud_missed_usd, 2),
        "fp_volume_usd": round(fp_volume_usd, 2),
        "fp_cost_usd": round(fp_cost_usd, 2),
        "net_gain_usd": round(net_gain_usd, 2),
    }


def ensure_fnr_metrics(channels_raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preenche fnr_pct e fn_value_pct ao carregar regras de JSON já calculado."""
    for ch in channels_raw:
        for item in ch.get("rules", []) + ch.get("greedy_or", []):
            for split_key in ("val", "test"):
                m = item.get(split_key)
                if not m:
                    continue
                total_pos = int(m.get("tp", 0)) + int(m.get("fn", 0))
                total_fraud_usd = float(m.get("fraud_avoided_usd", 0.0)) + float(m.get("fraud_missed_usd", 0.0))
                m["fnr_pct"] = round((int(m.get("fn", 0)) / total_pos * 100.0) if total_pos > 0 else 0.0, 2)
                m["fn_value_pct"] = round(
                    (float(m.get("fraud_missed_usd", 0.0)) / total_fraud_usd * 100.0) if total_fraud_usd > 0 else 0.0,
                    2,
                )
    return channels_raw


def compute_univariate_ranking(train_df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    y = train_df["is_fraud"].to_numpy(dtype=np.int8)
    total_pos = int(y.sum())
    total_neg = int(len(y) - total_pos)
    base_rate = total_pos / len(y)

    rows = []
    for feat in features:
        x = train_df[feat].to_numpy(dtype=np.float64)
        if np.nanstd(x) == 0.0:
            rows.append(
                {
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "direction": "Constante",
                    "roc_auc": 0.5,
                    "ks": 0.0,
                    "iv": 0.0,
                    "lift_top1": 1.0,
                }
            )
            continue

        raw_auc = float(roc_auc_score(y, x))
        if raw_auc >= 0.5:
            auc = raw_auc
            direction = "↑ Maior = Mais Fraude"
            score = x
        else:
            auc = 1.0 - raw_auc
            direction = "↓ Menor = Mais Fraude"
            score = -x

        # KS exato ordenado por score descendente
        order = np.argsort(-score, kind="mergesort")
        y_ord = y[order]
        cum_pos = np.cumsum(y_ord) / max(total_pos, 1)
        cum_neg = np.cumsum(1 - y_ord) / max(total_neg, 1)
        ks = float(np.max(np.abs(cum_pos - cum_neg))) * 100.0

        # Lift Top 1%
        thr_99 = np.quantile(score, 0.99)
        top_mask = score >= thr_99
        if top_mask.sum() > 0 and base_rate > 0:
            lift_top1 = float(y[top_mask].mean() / base_rate)
        else:
            lift_top1 = 1.0

        # Information Value (IV)
        uniq = np.unique(x)
        if len(uniq) <= 6:
            bins = pd.Series(x).astype("category")
        else:
            bins = pd.qcut(pd.Series(x), q=10, duplicates="drop")
        df_bin = pd.DataFrame({"bin": bins, "y": y})
        grp = df_bin.groupby("bin", observed=False)["y"].agg(["count", "sum"])
        bad = grp["sum"].to_numpy(dtype=np.float64) + 0.5
        good = (grp["count"].to_numpy(dtype=np.float64) - grp["sum"].to_numpy(dtype=np.float64)) + 0.5
        dist_bad = bad / bad.sum()
        dist_good = good / good.sum()
        iv = float(np.sum((dist_bad - dist_good) * np.log(dist_bad / dist_good)))

        rows.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "direction": direction,
                "roc_auc": round(auc, 4),
                "ks": round(ks, 2),
                "iv": round(iv, 4),
                "lift_top1": round(lift_top1, 2),
            }
        )

    return pd.DataFrame(rows).sort_values(["iv", "roc_auc"], ascending=[False, False]).reset_index(drop=True)


def extract_tree_rules(
    tree_est: DecisionTreeClassifier,
    feature_names: list[str],
    source_tag: str,
) -> list[tuple[list[Condition], str]]:
    """Extrai todas as folhas de uma árvore sklearn como listas de Conditions simplificadas."""
    t = tree_est.tree_
    extracted: list[tuple[list[Condition], str]] = []

    def recurse(node: int, path: list[Condition]) -> None:
        feat_idx = t.feature[node]
        if feat_idx == -2:  # leaf
            if path:
                simp = simplify_conditions(path)
                if simp:
                    extracted.append((simp, source_tag))
            return
        fname = feature_names[int(feat_idx)]
        thr = float(t.threshold[node])
        recurse(int(t.children_left[node]), path + [Condition(fname, "<=", thr)])
        recurse(int(t.children_right[node]), path + [Condition(fname, ">", thr)])

    recurse(0, [])
    return extracted


def jaccard_sim(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = int(np.logical_and(m1, m2).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(m1, m2).sum())
    return inter / union if union > 0 else 0.0


def build_domain_rules(train_df: pd.DataFrame, channel_key: str) -> list[tuple[list[Condition], str, str]]:
    p99_amt = float(round(np.quantile(train_df["amount"].to_numpy(), 0.99), 1))
    p95_mcc = float(round(np.quantile(train_df["mcc_fraud_rate_train"].to_numpy(), 0.95), 5))
    rules: list[tuple[list[Condition], str, str]] = [
        ([Condition("amount", ">=", p99_amt)], "Referência", f"Ref · Valor >= P99 do canal (US$ {p99_amt:.1f})"),
        ([Condition("mcc_fraud_rate_train", ">=", p95_mcc)], "Referência", "Ref · MCC Top 5% risco histórico"),
    ]
    if channel_key == "online":
        rules.append(([Condition("tx_count_1h", ">=", 2.0)], "Referência", "Ref · Velocidade >= 2 tx em 1h"))
        rules.append(([Condition("errors_count_1h", ">=", 1.0)], "Referência", "Ref · Histórico de erro na última 1h"))
    else:
        rules.append(([Condition("is_international", "==", 1.0)], "Referência", "Ref · Compra Internacional"))
        rules.append(
            ([Condition("is_international", "==", 1.0), Condition("amount", ">=", 50.0)], "Referência", "Ref · Internacional + Valor >= US$ 50")
        )
        if channel_key == "swipe":
            rules.append(([Condition("tx_count_1h", ">=", 2.0)], "Referência", "Ref · Velocidade >= 2 tx em 1h"))
        else:
            rules.append(([Condition("errors_count_1h", ">=", 1.0)], "Referência", "Ref · Histórico de erro na última 1h"))
    return rules


def discover_channel_rules(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    con = duckdb.connect()
    try:
        df = con.execute(f"SELECT * FROM read_parquet('{_sql_path(cfg['parquet'])}')").fetchdf()
    finally:
        con.close()

    train_mask = (df["split"] == "train").to_numpy()
    val_mask = (df["split"] == "val").to_numpy()
    test_mask = (df["split"] == "test").to_numpy()

    # Smoothed MCC fraud rate exclusivamente no treino daquele canal
    train_sub = df.loc[train_mask, ["mcc", "is_fraud"]]
    base_rate_train = float(train_sub["is_fraud"].mean())
    mcc_agg = train_sub.groupby("mcc")["is_fraud"].agg(["count", "sum"])
    prior_m = 500.0
    mcc_map = ((mcc_agg["sum"] + prior_m * base_rate_train) / (mcc_agg["count"] + prior_m)).to_dict()
    df["mcc_fraud_rate_train"] = df["mcc"].map(mcc_map).fillna(base_rate_train).astype(np.float32)

    features = [f for f in ALL_MODEL_FEATURES if not (cfg["key"] == "online" and f in PHYSICAL_ONLY_FEATURES)]

    train_df = df.loc[train_mask].reset_index(drop=True)
    val_df = df.loc[val_mask].reset_index(drop=True)
    test_df = df.loc[test_mask].reset_index(drop=True)

    # 1. Ranqueamento univariado no treino
    ranking_df = compute_univariate_ranking(train_df, features)

    # 2. Árvores rasas e ensemble para extração de regras
    X_train = train_df[features].to_numpy(dtype=np.float32)
    y_train = train_df["is_fraud"].to_numpy(dtype=np.int8)
    amt_train = train_df["amount"].to_numpy(dtype=np.float64)

    n_tr = len(train_df)
    min_leaf = max(200, int(0.0005 * n_tr))
    neg_cnt = float((y_train == 0).sum())
    pos_cnt = float(max((y_train == 1).sum(), 1))
    pos_ratio = neg_cnt / pos_cnt
    clipped_amt = np.clip(amt_train, 1.0, 2000.0)
    sw_amount = np.where(y_train == 1, clipped_amt * pos_ratio, clipped_amt)

    raw_candidates: list[tuple[list[Condition], str, str | None]] = []

    dt_d2 = DecisionTreeClassifier(max_depth=2, min_samples_leaf=min_leaf, class_weight="balanced", random_state=42)
    dt_d2.fit(X_train, y_train)
    for conds, tag in extract_tree_rules(dt_d2, features, "Árvore (d=2)"):
        raw_candidates.append((conds, tag, None))

    dt_d3 = DecisionTreeClassifier(max_depth=3, min_samples_leaf=min_leaf, class_weight="balanced", random_state=42)
    dt_d3.fit(X_train, y_train)
    for conds, tag in extract_tree_rules(dt_d3, features, "Árvore (d=3)"):
        raw_candidates.append((conds, tag, None))

    dt_amt = DecisionTreeClassifier(max_depth=3, min_samples_leaf=min_leaf, random_state=42)
    dt_amt.fit(X_train, y_train, sample_weight=sw_amount)
    for conds, tag in extract_tree_rules(dt_amt, features, "Árvore Ponderada ($)"):
        raw_candidates.append((conds, tag, None))

    rf = RandomForestClassifier(
        n_estimators=25,
        max_depth=3,
        max_samples=min(300_000, n_tr),
        class_weight="balanced",
        min_samples_leaf=150,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    for est in rf.estimators_:
        for conds, tag in extract_tree_rules(est, features, "Ensemble (RF d=3)"):
            raw_candidates.append((conds, tag, None))

    # Filtragem no treino + deduplicação por expressão canônica e Jaccard
    scored_tree_rules: list[dict[str, Any]] = []
    seen_exprs: set[str] = set()
    for conds, tag, custom_name in raw_candidates:
        expr = format_rule_expr(conds)
        if expr in seen_exprs:
            continue
        seen_exprs.add(expr)
        tr_m = eval_conditions_mask(train_df, conds)
        tr_metrics = compute_metrics(tr_m, y_train, amt_train)
        tr_rate = (tr_metrics["tp"] / max(tr_metrics["tp"] + tr_metrics["fp"], 1))
        lift = tr_rate / base_rate_train if base_rate_train > 0 else 0.0
        if tr_metrics["tp"] >= 15 and lift >= 3.0 and tr_metrics["fpr_pct"] <= 15.0:
            scored_tree_rules.append(
                {
                    "conds": conds,
                    "expr": expr,
                    "source": tag,
                    "name": custom_name,
                    "train_mask": tr_m,
                    "train_lift": lift,
                    "train_net": tr_metrics["net_gain_usd"],
                    "n_conds": len(conds),
                }
            )

    # Ordena priorizando ganho líquido e lift no treino, mantendo diversidade via Jaccard <= 0.85
    scored_tree_rules.sort(key=lambda r: (r["train_net"], r["train_lift"], -r["n_conds"]), reverse=True)
    selected_tree_rules: list[dict[str, Any]] = []
    for cand in scored_tree_rules:
        if any(jaccard_sim(cand["train_mask"], kept["train_mask"]) > 0.85 for kept in selected_tree_rules):
            continue
        selected_tree_rules.append(cand)
        if len(selected_tree_rules) >= 10:
            break

    # Adiciona regras de referência do domínio
    final_candidates: list[dict[str, Any]] = []
    seen_final_exprs: set[str] = set()
    for idx, r in enumerate(selected_tree_rules, start=1):
        seen_final_exprs.add(r["expr"])
        final_candidates.append(
            {
                "rule_id": f"{cfg['key'].upper()}_R{idx:02d}",
                "name": f"Regra Descoberta {idx:02d}",
                "expr": r["expr"],
                "source": r["source"],
                "conds": r["conds"],
            }
        )

    for idx, (conds, tag, title) in enumerate(build_domain_rules(train_df, cfg["key"]), start=1):
        expr = format_rule_expr(conds)
        if expr in seen_final_exprs:
            continue
        seen_final_exprs.add(expr)
        final_candidates.append(
            {
                "rule_id": f"{cfg['key'].upper()}_REF{idx:02d}",
                "name": title,
                "expr": expr,
                "source": tag,
                "conds": conds,
            }
        )

    # 3. Avaliação exata FP vs FN em 100% da Validação e 100% do Teste
    y_val = val_df["is_fraud"].to_numpy(dtype=np.int8)
    amt_val = val_df["amount"].to_numpy(dtype=np.float64)
    y_test = test_df["is_fraud"].to_numpy(dtype=np.int8)
    amt_test = test_df["amount"].to_numpy(dtype=np.float64)

    evaluated_rules: list[dict[str, Any]] = []
    val_masks: dict[str, np.ndarray] = {}
    test_masks: dict[str, np.ndarray] = {}

    for cand in final_candidates:
        vm = eval_conditions_mask(val_df, cand["conds"])
        tm = eval_conditions_mask(test_df, cand["conds"])
        val_masks[cand["rule_id"]] = vm
        test_masks[cand["rule_id"]] = tm
        val_m = compute_metrics(vm, y_val, amt_val)
        test_m = compute_metrics(tm, y_test, amt_test)
        evaluated_rules.append(
            {
                "rule_id": cand["rule_id"],
                "name": cand["name"],
                "expr": cand["expr"],
                "source": cand["source"],
                "val": val_m,
                "test": test_m,
            }
        )

    evaluated_rules.sort(key=lambda r: (r["val"]["net_gain_usd"], r["val"]["value_recall_pct"]), reverse=True)

    # 4. Combinação Incremental Gulosa (OR) no motor daquele canal
    greedy_steps: list[dict[str, Any]] = []
    pool = [r for r in evaluated_rules if r["val"]["fpr_pct"] <= 1.5 and r["val"]["tp"] >= 5]
    if not pool:
        pool = [r for r in evaluated_rules if r["val"]["tp"] >= 5]

    cum_val = np.zeros(len(val_df), dtype=bool)
    cum_test = np.zeros(len(test_df), dtype=bool)
    used_ids: set[str] = set()

    for step_idx in range(1, 6):
        best_choice = None
        best_score = -1e18
        for r in pool:
            rid = r["rule_id"]
            if rid in used_ids:
                continue
            cand_val = cum_val | val_masks[rid]
            new_m = compute_metrics(cand_val, y_val, amt_val)
            prev_m = compute_metrics(cum_val, y_val, amt_val) if step_idx > 1 else {"tp": 0, "fp": 0, "net_gain_usd": 0.0}
            marg_tp = new_m["tp"] - prev_m["tp"]
            marg_fp = new_m["fp"] - prev_m["fp"]
            marg_net = new_m["net_gain_usd"] - prev_m["net_gain_usd"]
            if marg_tp < 5 or new_m["fpr_pct"] > 2.5:
                continue
            if step_idx > 1 and marg_net <= 0:
                continue
            score = marg_net
            if score > best_score:
                best_score = score
                best_choice = (r, cand_val, cum_test | test_masks[rid], marg_tp, marg_fp)

        if best_choice is None:
            break
        chosen, next_val, next_test, marg_tp, marg_fp = best_choice
        used_ids.add(chosen["rule_id"])
        cum_val = next_val
        cum_test = next_test
        greedy_steps.append(
            {
                "step": step_idx,
                "added_rule_id": chosen["rule_id"],
                "added_expr": chosen["expr"],
                "marginal_val_tp": marg_tp,
                "marginal_val_fp": marg_fp,
                "val": compute_metrics(cum_val, y_val, amt_val),
                "test": compute_metrics(cum_test, y_test, amt_test),
            }
        )

    channel_summary = {
        "train_n": int(len(train_df)),
        "train_frauds": int(y_train.sum()),
        "train_rate_pct": round(float(y_train.mean() * 100.0), 4),
        "val_n": int(len(val_df)),
        "val_frauds": int(y_val.sum()),
        "val_rate_pct": round(float(y_val.mean() * 100.0), 4),
        "val_fraud_usd": round(float(amt_val[y_val == 1].sum()), 2),
        "test_n": int(len(test_df)),
        "test_frauds": int(y_test.sum()),
        "test_rate_pct": round(float(y_test.mean() * 100.0), 4),
        "test_fraud_usd": round(float(amt_test[y_test == 1].sum()), 2),
    }

    print(f"[ok] Canal {cfg['title']} processado em {time.perf_counter() - t0:.1f}s ({len(evaluated_rules)} regras avaliadas)")
    return {
        "key": cfg["key"],
        "title": cfg["title"],
        "split_note": cfg["split_note"],
        "drift_note": cfg["drift_note"],
        "summary": channel_summary,
        "ranking": ranking_df.to_dict(orient="records"),
        "rules": evaluated_rules,
        "greedy_or": greedy_steps,
    }


def fmt_int(val: Any) -> str:
    return f"{int(round(float(val))):,}".replace(",", ".")


def fmt_money(val: Any) -> str:
    v = float(val)
    s = f"{abs(v):,.0f}".replace(",", ".")
    return f"-US$ {s}" if v < 0 else f"US$ {s}"


def fmt_pct(val: Any, dec: int = 2) -> str:
    return f"{float(val):.{dec}f}%".replace(".", ",")


def fmt_fptp(val: Any) -> str:
    if val is None:
        return "—"
    return f"{float(val):.1f}:1".replace(".", ",")


def base_layout(
    height: int = 400,
    margin: dict[str, int] | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    layout: dict[str, Any] = {
        "template": "plotly_white",
        "autosize": True,
        "height": height,
        "margin": margin or {"l": 60, "r": 35, "t": 72, "b": 48},
        "font": {"family": "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", "size": 12, "color": "#1e293b"},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(248,250,252,0.7)",
        "hoverlabel": {"bgcolor": "#0f172a", "font": {"color": "#f8fafc", "size": 12}},
    }
    if title:
        layout["title"] = {"text": title, "x": 0.01, "xanchor": "left", "font": {"size": 15, "color": "#0f172a"}}
    return layout


def _source_group(source: str) -> str:
    if "Referência" in source:
        return "Referência de Negócio"
    if "Ensemble" in source:
        return "Ensemble (RF d=3)"
    return "Árvore Rasa"


def build_channel_charts(ch: dict[str, Any]) -> dict[str, str]:
    key = ch["key"]
    rank_df = pd.DataFrame(ch["ranking"]).head(15).sort_values("iv", ascending=True)
    max_iv = max(float(rank_df["iv"].max()), 0.5)

    # 1. Ranking de Variáveis (IV e ROC-AUC) com eixo Y compartilhado sem duplicação
    fig_rank = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=("Top 15 Variáveis por Information Value (IV)", "ROC-AUC Univariado + Lift Top 1% (Treino)"),
        horizontal_spacing=0.06,
    )
    fig_rank.add_trace(
        go.Bar(
            y=rank_df["label"].tolist(),
            x=rank_df["iv"].tolist(),
            orientation="h",
            marker_color="#2563eb",
            text=[f"{v:.3f}".replace(".", ",") for v in rank_df["iv"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>IV: %{x:.4f}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig_rank.add_trace(
        go.Bar(
            y=rank_df["label"].tolist(),
            x=rank_df["roc_auc"].tolist(),
            orientation="h",
            marker_color="#0f766e",
            text=[f"{v:.3f} · Lift {l:.1f}x".replace(".", ",") for v, l in zip(rank_df["roc_auc"], rank_df["lift_top1"])],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>ROC-AUC: %{x:.4f}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig_rank.update_layout(**base_layout(500, {"l": 215, "r": 30, "t": 65, "b": 40}))
    fig_rank.update_xaxes(range=[0, max_iv * 1.25], row=1, col=1)
    fig_rank.update_xaxes(
        range=[0.45, 1.42],
        tickvals=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        ticktext=["0,5", "0,6", "0,7", "0,8", "0,9", "1,0"],
        row=1,
        col=2,
    )

    # 2. Scatter Trade-off Direto: FPR (%) em escala log vs FNR (%) em 2 painéis (Validação | Teste)
    rules = ch["rules"]
    top6_ids = {r["rule_id"] for r in rules[:6]}
    max_fpr = max(
        [r[sk]["fpr_pct"] for r in rules for sk in ("val", "test")] + [1.0]
    )
    x_log_max = math.log10(max(max_fpr * 1.65, 1.5))
    x_log_min = math.log10(0.008)

    fig_trade = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=("Validação", "Teste Out-of-Time"),
        horizontal_spacing=0.07,
    )
    source_styles = [
        ("Árvore Rasa", "#2563eb", "circle"),
        ("Ensemble (RF d=3)", "#7c3aed", "diamond"),
        ("Referência de Negócio", "#d97706", "square"),
    ]
    for col_idx, split_key in [(1, "val"), (2, "test")]:
        fig_trade.add_shape(
            type="rect",
            x0=0.008,
            x1=0.5,
            y0=0,
            y1=25,
            fillcolor="rgba(16, 185, 129, 0.08)",
            line_width=0,
            layer="below",
            row=1,
            col=col_idx,
        )
        for src_label, color, symbol in source_styles:
            grp_rules = [r for r in rules if _source_group(r["source"]) == src_label]
            if not grp_rules:
                continue
            xs = [max(r[split_key]["fpr_pct"], 0.005) for r in grp_rules]
            ys = [r[split_key]["fnr_pct"] for r in grp_rules]
            sizes = [max(10.0, min(30.0, math.sqrt(max(r[split_key]["fraud_avoided_usd"], 1.0)) / 20.0)) for r in grp_rules]
            lbls = [r["rule_id"].split("_")[-1] if r["rule_id"] in top6_ids else "" for r in grp_rules]
            texts = [
                (
                    f"<b>{r['rule_id']} ({src_label})</b><br>"
                    f"{r['expr']}<br>"
                    f"FP: {fmt_int(r[split_key]['fp'])} ({r[split_key]['fpr_pct']:.3f}%) | "
                    f"FN: {fmt_int(r[split_key]['fn'])} ({r[split_key]['fnr_pct']:.2f}%)<br>"
                    f"TP: {fmt_int(r[split_key]['tp'])} | US$ FN Perdido: {fmt_money(r[split_key]['fraud_missed_usd'])}<br>"
                    f"Custo FP: {fmt_money(r[split_key]['fp_cost_usd'])} | Ganho Líquido: {fmt_money(r[split_key]['net_gain_usd'])}"
                )
                for r in grp_rules
            ]
            fig_trade.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="markers+text",
                    name=src_label,
                    legendgroup=src_label,
                    showlegend=(col_idx == 1),
                    text=lbls,
                    textposition="top center",
                    textfont={"size": 10, "color": "#1e293b"},
                    marker={"size": sizes, "color": color, "symbol": symbol, "opacity": 0.85, "line": {"width": 1, "color": "#ffffff"}},
                    hovertext=texts,
                    hoverinfo="text",
                ),
                row=1,
                col=col_idx,
            )

    fig_trade.update_layout(
        **base_layout(460, {"l": 65, "r": 25, "t": 95, "b": 55}, title="Trade-off Direto: Falso Positivo (FPR % em escala log) vs Falso Negativo (FNR %)"),
        legend={"orientation": "h", "y": 1.15, "x": 0.5, "xanchor": "center"},
    )
    fig_trade.update_xaxes(
        type="log",
        range=[x_log_min, x_log_max],
        tickvals=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
        ticktext=["0,01%", "0,05%", "0,1%", "0,25%", "0,5%", "1%", "2,5%", "5%", "10%"],
        title_text="FPR (%) — escala log (quanto menor, melhor)",
    )
    fig_trade.update_yaxes(range=[-5, 108], ticksuffix="%")
    fig_trade.update_yaxes(title_text="Taxa de Falso Negativo — FNR (%)", row=1, col=1)

    # 2B. Barras Horizontais Agrupadas: Qtd. FP vs Qtd. FN (Top 6 Regras)
    top6 = list(reversed(rules[:6]))
    r_labels = [r["rule_id"].split("_")[-1] for r in top6]
    max_val_cnt = max([max(r["val"]["fp"], r["val"]["fn"]) for r in top6] + [1])
    max_test_cnt = max([max(r["test"]["fp"], r["test"]["fn"]) for r in top6] + [1])

    fig_fp_fn = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=("Validação — Qtd. FP vs FN (Top 6)", "Teste Out-of-Time — Qtd. FP vs FN (Top 6)"),
        horizontal_spacing=0.08,
    )
    for col_idx, split_key in [(1, "val"), (2, "test")]:
        fig_fp_fn.add_trace(
            go.Bar(
                name="Falsos Positivos (FP)",
                y=r_labels,
                x=[r[split_key]["fp"] for r in top6],
                orientation="h",
                marker_color="#f59e0b",
                text=[fmt_int(r[split_key]["fp"]) for r in top6],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}<br>FP: %{text} (FPR %{customdata:.3f}%)<extra></extra>",
                customdata=[r[split_key]["fpr_pct"] for r in top6],
                legendgroup="fp",
                showlegend=(col_idx == 1),
            ),
            row=1,
            col=col_idx,
        )
        fig_fp_fn.add_trace(
            go.Bar(
                name="Falsos Negativos (FN)",
                y=r_labels,
                x=[r[split_key]["fn"] for r in top6],
                orientation="h",
                marker_color="#dc2626",
                text=[fmt_int(r[split_key]["fn"]) for r in top6],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}<br>FN: %{text} (FNR %{customdata:.2f}%)<extra></extra>",
                customdata=[r[split_key]["fnr_pct"] for r in top6],
                legendgroup="fn",
                showlegend=(col_idx == 1),
            ),
            row=1,
            col=col_idx,
        )
    fig_fp_fn.update_layout(
        **base_layout(440, {"l": 110, "r": 35, "t": 85, "b": 45}),
        barmode="group",
        legend={"orientation": "h", "y": 1.14, "x": 0.5, "xanchor": "center"},
    )
    fig_fp_fn.update_xaxes(range=[0, max_val_cnt * 1.28], row=1, col=1)
    fig_fp_fn.update_xaxes(range=[0, max_test_cnt * 1.28], row=1, col=2)

    # 3. Curva Incremental OR (1 passo = resumo 2 painéis; >=2 passos = evolução dual-axis)
    steps = ch["greedy_or"]
    if len(steps) == 1:
        s0 = steps[0]
        nets = [s0["val"]["net_gain_usd"], s0["test"]["net_gain_usd"]]
        rates = [s0["val"]["fpr_pct"], s0["test"]["fpr_pct"], s0["val"]["fnr_pct"], s0["test"]["fnr_pct"]]
        min_net, max_net = min(nets), max(nets)
        max_rate = max(rates + [1.0])

        fig_or = make_subplots(
            rows=1,
            cols=2,
            horizontal_spacing=0.12,
            subplot_titles=(
                f"Ganho Líquido — Regra Única ({s0['added_rule_id']})",
                "Taxas de Erro: Falso Positivo (FPR %) vs Falso Negativo (FNR %)",
            ),
        )
        fig_or.add_trace(
            go.Bar(
                x=["Validação", "Teste Out-of-Time"],
                y=nets,
                marker_color=["#3b82f6", "#059669"],
                text=[fmt_money(v) for v in nets],
                textposition="outside",
                cliponaxis=False,
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        fig_or.add_trace(
            go.Bar(
                name="FPR (%) — Falso Positivo",
                x=["Validação", "Teste Out-of-Time"],
                y=[s0["val"]["fpr_pct"], s0["test"]["fpr_pct"]],
                marker_color="#f59e0b",
                text=[fmt_pct(s0["val"]["fpr_pct"], 3), fmt_pct(s0["test"]["fpr_pct"], 3)],
                textposition="outside",
                cliponaxis=False,
            ),
            row=1,
            col=2,
        )
        fig_or.add_trace(
            go.Bar(
                name="FNR (%) — Falso Negativo",
                x=["Validação", "Teste Out-of-Time"],
                y=[s0["val"]["fnr_pct"], s0["test"]["fnr_pct"]],
                marker_color="#dc2626",
                text=[fmt_pct(s0["val"]["fnr_pct"], 2), fmt_pct(s0["test"]["fnr_pct"], 2)],
                textposition="outside",
                cliponaxis=False,
            ),
            row=1,
            col=2,
        )
        fig_or.update_layout(
            **base_layout(360, {"l": 60, "r": 35, "t": 85, "b": 45}),
            barmode="group",
            legend={"orientation": "h", "y": 1.14, "x": 0.5, "xanchor": "center"},
        )
        fig_or.update_yaxes(range=[min(0.0, min_net * 1.25), max(1.0, max_net * 1.25)], row=1, col=1)
        fig_or.update_yaxes(range=[0, max_rate * 1.35], ticksuffix="%", row=1, col=2)
        or_div = pio.to_html(fig_or, include_plotlyjs=False, full_html=False, div_id=f"chart_{key}_or", config={"responsive": True, "displaylogo": False})
    elif len(steps) >= 2:
        nets = [s["val"]["net_gain_usd"] for s in steps] + [s["test"]["net_gain_usd"] for s in steps]
        fnrs = [s["val"]["fnr_pct"] for s in steps] + [s["test"]["fnr_pct"] for s in steps]
        min_net, max_net = min(nets), max(nets)
        max_fnr = max(fnrs + [5.0])

        fig_or = make_subplots(specs=[[{"secondary_y": True}]])
        x_lbls = [f"Passo {s['step']} (+{s['added_rule_id'].split('_')[-1]})" for s in steps]
        fig_or.add_trace(
            go.Bar(
                x=x_lbls,
                y=[s["val"]["net_gain_usd"] for s in steps],
                name="Ganho Líquido Val (US$)",
                marker_color="#3b82f6",
                opacity=0.84,
                text=[fmt_money(s["val"]["net_gain_usd"]) for s in steps],
                textposition="outside",
                cliponaxis=False,
            ),
            secondary_y=False,
        )
        fig_or.add_trace(
            go.Bar(
                x=x_lbls,
                y=[s["test"]["net_gain_usd"] for s in steps],
                name="Ganho Líquido Teste (US$)",
                marker_color="#059669",
                opacity=0.84,
                text=[fmt_money(s["test"]["net_gain_usd"]) for s in steps],
                textposition="outside",
                cliponaxis=False,
            ),
            secondary_y=False,
        )
        fig_or.add_trace(
            go.Scatter(
                x=x_lbls,
                y=[s["val"]["fnr_pct"] for s in steps],
                name="FNR Val (%)",
                mode="lines+markers+text",
                text=[fmt_pct(s["val"]["fnr_pct"], 1) for s in steps],
                textposition="top center",
                line={"color": "#dc2626", "width": 2.5},
            ),
            secondary_y=True,
        )
        fig_or.add_trace(
            go.Scatter(
                x=x_lbls,
                y=[s["test"]["fnr_pct"] for s in steps],
                name="FNR Teste (%)",
                mode="lines+markers+text",
                text=[fmt_pct(s["test"]["fnr_pct"], 1) for s in steps],
                textposition="bottom center",
                line={"color": "#f97316", "width": 2.5, "dash": "dash"},
            ),
            secondary_y=True,
        )
        fig_or.update_layout(
            **base_layout(390, {"l": 65, "r": 65, "t": 95, "b": 45}, title="Combinação Incremental em OR (Ganho Líquido vs Queda de Falso Negativo — FNR %)"),
            barmode="group",
            legend={"orientation": "h", "y": 1.14, "x": 0.5, "xanchor": "center"},
        )
        fig_or.update_yaxes(title_text="Ganho Líquido (US$)", range=[min(0.0, min_net * 1.25), max(1.0, max_net * 1.28)], secondary_y=False)
        fig_or.update_yaxes(title_text="Taxa de Falso Negativo — FNR (%)", range=[0, max_fnr * 1.35], secondary_y=True, ticksuffix="%")
        or_div = pio.to_html(fig_or, include_plotlyjs=False, full_html=False, div_id=f"chart_{key}_or", config={"responsive": True, "displaylogo": False})
    else:
        or_div = "<p style='color:#64748b;font-size:13px;'>Nenhuma combinação incremental atendeu ao teto de FPR ≤ 2,5% com ganho líquido positivo.</p>"

    return {
        "rank": pio.to_html(fig_rank, include_plotlyjs=False, full_html=False, div_id=f"chart_{key}_rank", config={"responsive": True, "displaylogo": False}),
        "trade": pio.to_html(fig_trade, include_plotlyjs=False, full_html=False, div_id=f"chart_{key}_trade", config={"responsive": True, "displaylogo": False}),
        "fp_fn_bars": pio.to_html(fig_fp_fn, include_plotlyjs=False, full_html=False, div_id=f"chart_{key}_fp_fn_bars", config={"responsive": True, "displaylogo": False}),
        "or_curve": or_div,
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Fase 2 · Variáveis e Regras Candidatas por Canal</title>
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
    .wrap { max-width: 1420px; margin: 0 auto; }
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
    .tab-buttons { display: flex; gap: 10px; flex-wrap: wrap; max-width: 1420px; margin: 0 auto; align-items: center; }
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
    main { max-width: 1420px; margin: 24px auto 48px; padding: 0 24px; }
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
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }
    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 15px 18px;
    }
    .kpi-label { font-size: 11px; font-weight: 700; text-transform: uppercase; color: var(--slate-600); margin-bottom: 5px; }
    .kpi-val { font-size: 21px; font-weight: 700; color: var(--slate-900); }
    .kpi-sub { font-size: 12px; color: var(--slate-600); margin-top: 3px; }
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
    td.wrap-col { white-space: normal; min-width: 240px; }
    code { background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 11.5px; color: #0f172a; }
    .tag { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
    .tag-tree { background: #dbeafe; color: #1e40af; }
    .tag-ens { background: #ede9fe; color: #5b21b6; }
    .tag-ref { background: #fef3c7; color: #92400e; }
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
      <div class="badge">FASE 2 · VARIÁVEIS POINT-IN-TIME & DESCOBERTA DE REGRAS POR CANAL</div>
      <h1>Motor Antifraude: Regras Sugeridas e Impacto FP vs FN por Canal</h1>
      <p class="subtitle">Cada canal (Online, Chip e Swipe) possui fluxo isolado, atributos calculados estritamente no passado e medição financeira de Falso Positivo vs Falso Negativo.</p>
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
      <strong>Premissas de Impacto Financeiro (simulação explícita para comparação justa):</strong>
      <strong>FN (Fraude Perdida)</strong> = 100% do valor da transação fraudulenta não bloqueada ·
      <strong>FP (Custo de Fricção)</strong> = 2% de margem perdida sobre o valor legítimo bloqueado + US$ 2,00 de custo operacional/atrito por alerta ·
      <strong>Ganho Líquido</strong> = Fraude Evitada (TP) − Custo Total de FP.
    </div>

    {% for ch in channels %}
    <div id="panel-{{ ch.key }}" class="tab-panel {{ 'active' if loop.first else '' }}">
      <div class="info-banner">
        <strong>Contexto Temporal ({{ ch.title }}):</strong> {{ ch.split_note }}<br/>
        <strong>Comportamento Observado:</strong> {{ ch.drift_note }}
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Treino (Descoberta)</div>
          <div class="kpi-val">{{ ch.summary_fmt.train_n }} tx</div>
          <div class="kpi-sub">{{ ch.summary_fmt.train_frauds }} fraudes ({{ ch.summary_fmt.train_rate_pct }})</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Validação (Seleção)</div>
          <div class="kpi-val">{{ ch.summary_fmt.val_n }} tx</div>
          <div class="kpi-sub">{{ ch.summary_fmt.val_frauds }} fraudes ({{ ch.summary_fmt.val_rate_pct }}) · {{ ch.summary_fmt.val_fraud_usd }}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Teste Out-of-Time</div>
          <div class="kpi-val">{{ ch.summary_fmt.test_n }} tx</div>
          <div class="kpi-sub">{{ ch.summary_fmt.test_frauds }} fraudes ({{ ch.summary_fmt.test_rate_pct }}) · {{ ch.summary_fmt.test_fraud_usd }}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Melhor Regra Individual (Val)</div>
          <div class="kpi-val">{{ ch.best_rule.rule_id }}</div>
          <div class="kpi-sub">Ganho Líq. Val: {{ ch.best_rule_fmt.val_net }} · Teste: {{ ch.best_rule_fmt.test_net }}</div>
        </div>
      </div>

      <div class="card">
        <h2>1. Poder Preditivo das Variáveis Point-in-Time (Treino)</h2>
        <p class="desc">Ranqueamento univariado por Information Value (IV), ROC-AUC e Lift no Top 1% antes da extração de regras.</p>
        {{ ch.charts.rank | safe }}
      </div>

      <div class="card">
        <h2>2. Trade-off Direto: Falso Positivo (FPR %) vs Falso Negativo (FNR %)</h2>
        <p class="desc">Cada ponto representa uma regra sugerida (eixo X em escala logarítmica para separar regras de baixo FPR; região verde = Zona Ideal com FPR ≤ 0,5% e FNR ≤ 25%). Passe o mouse para detalhes completos.</p>
        {{ ch.charts.trade | safe }}
      </div>

      <div class="card">
        <h2>2B. Comparativo Direto das Top 6 Regras: Qtd. de Falsos Positivos vs Falsos Negativos</h2>
        <p class="desc">Confronto direto em volume absoluto de erros (FP em laranja vs FN em vermelho) na Validação e no Teste Out-of-Time.</p>
        {{ ch.charts.fp_fn_bars | safe }}
      </div>

      <div class="card">
        <h2>3. Sugestões de Regras & Tabela Completa de Impactos (FP vs FN)</h2>
        <p class="desc">Regras mineradas via Árvores de Decisão Rasas / Ensemble vs Regras de Referência de Negócio, ordenadas por Ganho Líquido na Validação.</p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th class="th-group th-rule" colspan="3">Definição da Regra</th>
                <th class="th-group th-val" colspan="9">Validação</th>
                <th class="th-group th-test" colspan="5">Teste Out-of-Time</th>
              </tr>
              <tr>
                <th>ID</th>
                <th>Origem</th>
                <th>Regra Sugerida (IF ...)</th>
                <th>FP</th>
                <th>FPR</th>
                <th>FN</th>
                <th>FNR</th>
                <th>TP</th>
                <th>FP:TP</th>
                <th>US$ FN (Perdido)</th>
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
              {% for r in ch.rules_fmt %}
              <tr>
                <td><strong>{{ r.rule_id }}</strong></td>
                <td><span class="tag {{ r.tag_class }}">{{ r.source }}</span></td>
                <td class="wrap-col"><code>{{ r.expr }}</code></td>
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
        <h2>4. Simulação do Motor em OR (Redução de Falso Negativo vs Falso Positivo Adicional)</h2>
        <p class="desc">
          Adição gulosa de regras complementares (até 5 regras) respeitando teto de FPR ≤ 2,5% e ganho líquido marginal positivo na Validação.
          {% if ch.greedy_fmt | length == 1 %}
          <strong>Nota:</strong> Neste canal, 1 única regra já reduziu o Falso Negativo próximo de 0% — nenhuma regra adicional trouxe ganho líquido marginal positivo.
          {% endif %}
        </p>
        {{ ch.charts.or_curve | safe }}
        {% if ch.greedy_fmt %}
        <div class="table-wrap" style="margin-top: 14px;">
          <table>
            <thead>
              <tr>
                <th class="th-group th-rule" colspan="5">Passo Incremental (Validação)</th>
                <th class="th-group th-val" colspan="5">Acumulado Validação</th>
                <th class="th-group th-test" colspan="5">Acumulado Teste Out-of-Time</th>
              </tr>
              <tr>
                <th>Passo</th>
                <th>Regra Adicionada</th>
                <th>Condição</th>
                <th>+FP</th>
                <th>-FN</th>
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
              {% for g in ch.greedy_fmt %}
              <tr>
                <td><strong>{{ g.step }}</strong></td>
                <td><strong>{{ g.added_rule_id }}</strong></td>
                <td class="wrap-col"><code>{{ g.added_expr }}</code></td>
                <td>+{{ g.marg_fp }}</td>
                <td class="num-pos">-{{ g.marg_fn_reduced }}</td>
                <td>{{ g.val_fp }}</td>
                <td>{{ g.val_fpr }}</td>
                <td>{{ g.val_fn }}</td>
                <td>{{ g.val_fnr }}</td>
                <td class="{{ 'num-pos' if g.val_net_num >= 0 else 'num-neg' }}">{{ g.val_net }}</td>
                <td>{{ g.test_fp }}</td>
                <td>{{ g.test_fpr }}</td>
                <td>{{ g.test_fn }}</td>
                <td>{{ g.test_fnr }}</td>
                <td class="{{ 'num-pos' if g.test_net_num >= 0 else 'num-neg' }}">{{ g.test_net }}</td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
        {% endif %}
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
        s = ch["summary"]
        summary_fmt = {
            "train_n": fmt_int(s["train_n"]),
            "train_frauds": fmt_int(s["train_frauds"]),
            "train_rate_pct": fmt_pct(s["train_rate_pct"], 3),
            "val_n": fmt_int(s["val_n"]),
            "val_frauds": fmt_int(s["val_frauds"]),
            "val_rate_pct": fmt_pct(s["val_rate_pct"], 3),
            "val_fraud_usd": fmt_money(s["val_fraud_usd"]),
            "test_n": fmt_int(s["test_n"]),
            "test_frauds": fmt_int(s["test_frauds"]),
            "test_rate_pct": fmt_pct(s["test_rate_pct"], 3),
            "test_fraud_usd": fmt_money(s["test_fraud_usd"]),
        }

        rules_fmt = []
        for r in ch["rules"]:
            src = r["source"]
            tag_class = "tag-ref" if "Referência" in src else ("tag-ens" if "Ensemble" in src else "tag-tree")
            v, t = r["val"], r["test"]
            rules_fmt.append(
                {
                    "rule_id": r["rule_id"],
                    "source": src,
                    "tag_class": tag_class,
                    "expr": r["expr"],
                    "val_tp": fmt_int(v["tp"]),
                    "val_fp": fmt_int(v["fp"]),
                    "val_fn": fmt_int(v["fn"]),
                    "val_fnr": fmt_pct(v["fnr_pct"], 2),
                    "val_fpr": fmt_pct(v["fpr_pct"], 3),
                    "val_fptp": fmt_fptp(v["fp_tp_ratio"]),
                    "val_missed": fmt_money(v["fraud_missed_usd"]),
                    "val_fp_cost": fmt_money(v["fp_cost_usd"]),
                    "val_net": fmt_money(v["net_gain_usd"]),
                    "val_net_num": v["net_gain_usd"],
                    "test_tp": fmt_int(t["tp"]),
                    "test_fp": fmt_int(t["fp"]),
                    "test_fn": fmt_int(t["fn"]),
                    "test_fnr": fmt_pct(t["fnr_pct"], 2),
                    "test_fpr": fmt_pct(t["fpr_pct"], 3),
                    "test_net": fmt_money(t["net_gain_usd"]),
                    "test_net_num": t["net_gain_usd"],
                }
            )

        greedy_fmt = []
        for g in ch["greedy_or"]:
            v, t = g["val"], g["test"]
            greedy_fmt.append(
                {
                    "step": g["step"],
                    "added_rule_id": g["added_rule_id"],
                    "added_expr": g["added_expr"],
                    "marg_fn_reduced": fmt_int(g["marginal_val_tp"]),
                    "marg_fp": fmt_int(g["marginal_val_fp"]),
                    "val_fp": fmt_int(v["fp"]),
                    "val_fn": fmt_int(v["fn"]),
                    "val_fnr": fmt_pct(v["fnr_pct"], 2),
                    "val_fpr": fmt_pct(v["fpr_pct"], 3),
                    "val_net": fmt_money(v["net_gain_usd"]),
                    "val_net_num": v["net_gain_usd"],
                    "test_fp": fmt_int(t["fp"]),
                    "test_fn": fmt_int(t["fn"]),
                    "test_fnr": fmt_pct(t["fnr_pct"], 2),
                    "test_fpr": fmt_pct(t["fpr_pct"], 3),
                    "test_net": fmt_money(t["net_gain_usd"]),
                    "test_net_num": t["net_gain_usd"],
                }
            )

        best_rule = ch["rules"][0]
        formatted.append(
            {
                "key": ch["key"],
                "title": ch["title"],
                "split_note": ch["split_note"],
                "drift_note": ch["drift_note"],
                "summary_fmt": summary_fmt,
                "best_rule": best_rule,
                "best_rule_fmt": {
                    "val_net": fmt_money(best_rule["val"]["net_gain_usd"]),
                    "test_net": fmt_money(best_rule["test"]["net_gain_usd"]),
                },
                "charts": build_channel_charts(ch),
                "rules_fmt": rules_fmt,
                "greedy_fmt": greedy_fmt,
            }
        )
    return formatted


def main() -> None:
    parser = argparse.ArgumentParser(description="Descoberta de regras e relatório FP vs FN por canal.")
    parser.add_argument(
        "--from-json",
        action="store_true",
        help="Regenera o HTML rapidamente a partir de reports/regras_candidatas_por_canal.json.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.from_json:
        if not OUT_JSON.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {OUT_JSON}")
        channels_raw = ensure_fnr_metrics(json.loads(OUT_JSON.read_text(encoding="utf-8")))
    else:
        channels_raw = ensure_fnr_metrics([discover_channel_rules(cfg) for cfg in CHANNEL_META])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(channels_raw, indent=2, ensure_ascii=False), encoding="utf-8")

    channels_view = format_for_html(channels_raw)
    html = Template(HTML_TEMPLATE).render(channels=channels_view)
    OUT_HTML.write_text(html, encoding="utf-8")

    print(f"\n[ok] HTML salvo em {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    print(f"[ok] JSON salvo em {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)")
    print(f"[ok] Pipeline concluído em {time.perf_counter() - t0:.1f}s")

    for ch in channels_raw:
        print(f"\n================ {ch['title']} ================")
        print("Top 5 Variáveis (Treino):")
        print(pd.DataFrame(ch["ranking"]).head(5)[["feature", "roc_auc", "ks", "iv", "lift_top1", "direction"]].to_string(index=False))
        print("\nTop 5 Regras (Validação -> Teste Out-of-Time | FP vs FN):")
        rows = []
        for r in ch["rules"][:5]:
            v, t = r["val"], r["test"]
            rows.append(
                {
                    "id": r["rule_id"],
                    "origem": r["source"],
                    "regra": r["expr"],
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
        if ch["greedy_or"]:
            last_g = ch["greedy_or"][-1]
            print(
                f"Motor OR ({last_g['step']} regras) -> "
                f"Val: FP={last_g['val']['fp']} (FPR={last_g['val']['fpr_pct']}%) | FN={last_g['val']['fn']} (FNR={last_g['val']['fnr_pct']}%) | Net=${last_g['val']['net_gain_usd']:,.0f} || "
                f"Test: FP={last_g['test']['fp']} (FPR={last_g['test']['fpr_pct']}%) | FN={last_g['test']['fn']} (FNR={last_g['test']['fnr_pct']}%) | Net=${last_g['test']['net_gain_usd']:,.0f}"
            )


if __name__ == "__main__":
    main()
