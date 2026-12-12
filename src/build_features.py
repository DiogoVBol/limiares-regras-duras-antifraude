"""Engenharia de atributos point-in-time (zero data leakage) por canal via DuckDB."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

NUMERIC_FEATURES = [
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
]

CHANNEL_CONFIGS = [
    {
        "key": "online",
        "use_chip": "Online Transaction",
        "out_file": "features_online.parquet",
        "min_year": 2012,
        "max_year": 2016,
        "train_years": (2012, 2014),
        "val_year": 2015,
        "test_year": 2016,
    },
    {
        "key": "chip",
        "use_chip": "Chip Transaction",
        "out_file": "features_chip.parquet",
        "min_year": 2015,
        "max_year": 2019,
        "train_years": (2015, 2017),
        "val_year": 2018,
        "test_year": 2019,
    },
    {
        "key": "swipe",
        "use_chip": "Swipe Transaction",
        "out_file": "features_swipe.parquet",
        "min_year": 2015,
        "max_year": 2019,
        "train_years": (2015, 2017),
        "val_year": 2018,
        "test_year": 2019,
    },
]


def _sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def build_base_features_table(con: duckdb.DuckDBPyConnection) -> None:
    """Computa features estritamente no passado (2011 como warm-up; 2012-2019 para modelagem)."""
    tx_p = _sql_path(PROCESSED_DIR / "transactions.parquet")
    cards_p = _sql_path(PROCESSED_DIR / "cards.parquet")
    users_p = _sql_path(PROCESSED_DIR / "users.parquet")

    t0 = time.perf_counter()
    print("[info] Computando atributos point-in-time (warm-up 2011 + universo 2012-2019)...")

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE engineered_all AS
        WITH raw_with_errors AS (
            SELECT
                t.*,
                ROW_NUMBER() OVER (ORDER BY t.tx_timestamp, t.user_id, t.card_id, t.mcc, t.amount) AS tx_seq,
                COALESCE(
                    SUM(CASE WHEN t.errors IS NOT NULL THEN 1 ELSE 0 END) OVER (
                        PARTITION BY t.user_id, t.card_id
                        ORDER BY t.tx_timestamp
                        RANGE BETWEEN INTERVAL '1 hour' PRECEDING AND INTERVAL '1 second' PRECEDING
                    ),
                    0
                )::INTEGER AS errors_count_1h,
                COALESCE(
                    SUM(CASE WHEN t.errors IS NOT NULL THEN 1 ELSE 0 END) OVER (
                        PARTITION BY t.user_id, t.card_id
                        ORDER BY t.tx_timestamp
                        RANGE BETWEEN INTERVAL '24 hours' PRECEDING AND INTERVAL '1 second' PRECEDING
                    ),
                    0
                )::INTEGER AS errors_count_24h
            FROM read_parquet('{tx_p}') t
            WHERE t.year BETWEEN 2011 AND 2019
        ),
        pos_tx AS (
            SELECT
                r.*,
                u.state AS user_state,
                COALESCE(u.fico_score, 700)::INTEGER AS fico_score,
                COALESCE(c.credit_limit, 0.0)::DOUBLE AS credit_limit,
                CASE WHEN UPPER(COALESCE(c.has_chip, 'NO')) = 'YES' THEN 1 ELSE 0 END::TINYINT AS has_chip_flag,
                (r.merchant_city IS DISTINCT FROM 'ONLINE' AND r.merchant_state IS NOT NULL) AS is_physical_state,
                LAG(r.tx_timestamp) OVER (
                    PARTITION BY r.user_id, r.card_id
                    ORDER BY r.tx_timestamp, r.tx_seq
                ) AS prev_tx_ts,
                COUNT(*) OVER (
                    PARTITION BY r.user_id, r.card_id
                    ORDER BY r.tx_timestamp, r.tx_seq
                    ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
                ) AS prev_cnt_30,
                AVG(r.amount) OVER (
                    PARTITION BY r.user_id, r.card_id
                    ORDER BY r.tx_timestamp, r.tx_seq
                    ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
                ) AS prev_avg_30,
                STDDEV_SAMP(r.amount) OVER (
                    PARTITION BY r.user_id, r.card_id
                    ORDER BY r.tx_timestamp, r.tx_seq
                    ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
                ) AS prev_std_30,
                MAX(r.amount) OVER (
                    PARTITION BY r.user_id, r.card_id
                    ORDER BY r.tx_timestamp, r.tx_seq
                    ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
                ) AS prev_max_30,
                COALESCE(
                    COUNT(*) OVER (
                        PARTITION BY r.user_id, r.card_id
                        ORDER BY r.tx_timestamp
                        RANGE BETWEEN INTERVAL '15 minutes' PRECEDING AND INTERVAL '1 second' PRECEDING
                    ),
                    0
                )::INTEGER AS tx_count_15m,
                COALESCE(
                    COUNT(*) OVER (
                        PARTITION BY r.user_id, r.card_id
                        ORDER BY r.tx_timestamp
                        RANGE BETWEEN INTERVAL '1 hour' PRECEDING AND INTERVAL '1 second' PRECEDING
                    ),
                    0
                )::INTEGER AS tx_count_1h,
                COALESCE(
                    COUNT(*) OVER (
                        PARTITION BY r.user_id, r.card_id
                        ORDER BY r.tx_timestamp
                        RANGE BETWEEN INTERVAL '24 hours' PRECEDING AND INTERVAL '1 second' PRECEDING
                    ),
                    0
                )::INTEGER AS tx_count_24h,
                COALESCE(
                    SUM(r.amount) OVER (
                        PARTITION BY r.user_id, r.card_id
                        ORDER BY r.tx_timestamp
                        RANGE BETWEEN INTERVAL '1 hour' PRECEDING AND INTERVAL '1 second' PRECEDING
                    ),
                    0.0
                )::DOUBLE AS amt_sum_1h,
                COALESCE(
                    SUM(r.amount) OVER (
                        PARTITION BY r.user_id, r.card_id
                        ORDER BY r.tx_timestamp
                        RANGE BETWEEN INTERVAL '24 hours' PRECEDING AND INTERVAL '1 second' PRECEDING
                    ),
                    0.0
                )::DOUBLE AS amt_sum_24h,
                COUNT(*) OVER (
                    PARTITION BY r.user_id, r.merchant_state
                    ORDER BY r.tx_timestamp, r.tx_seq
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS prior_user_state_cnt,
                COUNT(*) OVER (
                    PARTITION BY r.user_id, r.mcc
                    ORDER BY r.tx_timestamp, r.tx_seq
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS prior_user_mcc_cnt,
                COUNT(*) OVER (
                    PARTITION BY r.user_id, r.merchant_name
                    ORDER BY r.tx_timestamp, r.tx_seq
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS prior_user_merchant_cnt
            FROM raw_with_errors r
            JOIN read_parquet('{users_p}') u ON r.user_id = u.user_id
            JOIN read_parquet('{cards_p}') c ON r.user_id = c.user_id AND r.card_id = c.card_id
            WHERE r.amount > 0
        ),
        with_phys_lag AS (
            SELECT
                p.*,
                LAG(p.merchant_state) OVER (
                    PARTITION BY p.user_id, p.is_physical_state
                    ORDER BY p.tx_timestamp, p.tx_seq
                ) AS prev_phys_state,
                LAG(p.tx_timestamp) OVER (
                    PARTITION BY p.user_id, p.is_physical_state
                    ORDER BY p.tx_timestamp, p.tx_seq
                ) AS prev_phys_ts
            FROM pos_tx p
        )
        SELECT
            user_id,
            card_id,
            tx_timestamp,
            year,
            use_chip,
            COALESCE(mcc, -1)::INTEGER AS mcc,
            credit_limit,
            fico_score,
            has_chip_flag,
            is_fraud,
            amount::DOUBLE AS amount,
            CASE WHEN credit_limit > 0 THEN amount / credit_limit ELSE 0.0 END::DOUBLE AS amount_to_limit_ratio,
            CASE WHEN prev_cnt_30 > 0 AND prev_avg_30 > 0 THEN amount / prev_avg_30 ELSE 1.0 END::DOUBLE AS amount_vs_card_avg,
            CASE WHEN prev_cnt_30 >= 3 AND prev_std_30 > 1.0 THEN (amount - prev_avg_30) / prev_std_30 ELSE 0.0 END::DOUBLE AS amount_zscore_card,
            CASE WHEN prev_cnt_30 > 0 AND amount > prev_max_30 THEN 1 ELSE 0 END::TINYINT AS is_new_max_30tx,
            GREATEST(COALESCE(EPOCH(tx_timestamp - prev_tx_ts) / 60.0, 99999.0), 0.0)::DOUBLE AS mins_since_prev_tx,
            tx_count_15m,
            tx_count_1h,
            tx_count_24h,
            amt_sum_1h,
            amt_sum_24h,
            CASE WHEN merchant_state IS NOT NULL AND LENGTH(merchant_state) > 2 THEN 1 ELSE 0 END::TINYINT AS is_international,
            CASE WHEN merchant_state IS NOT NULL AND LENGTH(merchant_state) = 2 AND merchant_state <> user_state THEN 1 ELSE 0 END::TINYINT AS is_other_us_state,
            CASE WHEN hour BETWEEN 0 AND 5 THEN 1 ELSE 0 END::TINYINT AS is_night_tx,
            hour::TINYINT AS hour,
            CASE WHEN merchant_state IS NOT NULL AND prior_user_state_cnt = 0 THEN 1 ELSE 0 END::TINYINT AS is_new_state_for_user,
            CASE WHEN mcc IS NOT NULL AND prior_user_mcc_cnt = 0 THEN 1 ELSE 0 END::TINYINT AS is_new_mcc_for_user,
            CASE WHEN merchant_name IS NOT NULL AND prior_user_merchant_cnt = 0 THEN 1 ELSE 0 END::TINYINT AS is_new_merchant_for_user,
            CASE
                WHEN is_physical_state
                 AND prev_phys_state IS NOT NULL
                 AND prev_phys_state <> merchant_state
                 AND EPOCH(tx_timestamp - prev_phys_ts) / 60.0 <= 360.0
                THEN 1 ELSE 0
            END::TINYINT AS state_changed_6h,
            errors_count_1h,
            errors_count_24h
        FROM with_phys_lag
        WHERE year BETWEEN 2012 AND 2019;
        """
    )
    print(f"[ok] Tabela temporária engineered_all criada em {time.perf_counter() - t0:.1f}s")


def export_channels(con: duckdb.DuckDBPyConnection, force: bool = False) -> None:
    """Exporta um Parquet separado por canal com o split temporal específico daquela onda de fraude."""
    for cfg in CHANNEL_CONFIGS:
        out_path = PROCESSED_DIR / cfg["out_file"]
        if out_path.exists() and not force:
            print(f"[skip] {out_path} já existe.")
            continue

        tr_start, tr_end = cfg["train_years"]
        val_y = cfg["val_year"]
        te_y = cfg["test_year"]
        chip_val = cfg["use_chip"]

        t0 = time.perf_counter()
        con.execute(
            f"""
            COPY (
                SELECT
                    *,
                    CASE
                        WHEN year BETWEEN {tr_start} AND {tr_end} THEN 'train'
                        WHEN year = {val_y} THEN 'val'
                        WHEN year = {te_y} THEN 'test'
                    END AS split
                FROM engineered_all
                WHERE use_chip = '{chip_val}'
                  AND year BETWEEN {cfg['min_year']} AND {cfg['max_year']}
            ) TO '{_sql_path(out_path)}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
        print(f"[ok] Exportado {out_path.name} ({out_path.stat().st_size / (1024**2):.1f} MB) em {time.perf_counter() - t0:.1f}s")


def validate_features() -> None:
    """Valida contagem por split, ausência de NaN/Inf e sanidade das features exportadas."""
    con = duckdb.connect()
    try:
        nan_checks = ", ".join(
            f"SUM(CASE WHEN {col} IS NULL OR ISNAN({col}::DOUBLE) OR ISINF({col}::DOUBLE) THEN 1 ELSE 0 END) AS bad_{col}"
            for col in NUMERIC_FEATURES
        )
        for cfg in CHANNEL_CONFIGS:
            out_path = PROCESSED_DIR / cfg["out_file"]
            p = _sql_path(out_path)
            print(f"\n=== Validação: {cfg['out_file']} ({cfg['use_chip']}) ===")
            split_df = con.execute(
                f"""
                SELECT
                    split,
                    MIN(year) AS min_year,
                    MAX(year) AS max_year,
                    COUNT(*) AS n_tx,
                    SUM(is_fraud) AS n_frauds,
                    ROUND(SUM(is_fraud) * 100.0 / COUNT(*), 4) AS fraud_rate_pct
                FROM read_parquet('{p}')
                GROUP BY split
                ORDER BY min_year
                """
            ).fetchdf()
            print(split_df.to_string(index=False))

            bad_row = con.execute(f"SELECT {nan_checks} FROM read_parquet('{p}')").fetchone()
            bad_cols = {col: int(cnt) for col, cnt in zip(NUMERIC_FEATURES, bad_row) if cnt and int(cnt) > 0}
            assert not bad_cols, f"Encontrados NaN/Inf/Null em {cfg['out_file']}: {bad_cols}"
            assert set(split_df["split"]) == {"train", "val", "test"}, f"Splits incompletos em {cfg['out_file']}"
            assert (split_df["n_frauds"] > 0).all(), f"Algum split sem fraudes em {cfg['out_file']}"
        print("\n[ok] Todas as validações de features por canal passaram com sucesso (0 NaN/Inf/Null).")
    finally:
        con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Constrói features point-in-time por canal.")
    parser.add_argument("--force", action="store_true", help="Sobrescreve Parquets de features existentes.")
    args = parser.parse_args()

    needed = [PROCESSED_DIR / cfg["out_file"] for cfg in CHANNEL_CONFIGS]
    if args.force or any(not p.exists() for p in needed):
        con = duckdb.connect()
        try:
            build_base_features_table(con)
            export_channels(con, force=args.force)
        finally:
            con.close()
    else:
        print("[skip] Todos os Parquets de features já existem.")

    validate_features()


if __name__ == "__main__":
    main()
