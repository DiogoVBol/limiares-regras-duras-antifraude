"""Data ingestion and Parquet conversion for the IBM Credit Card Transactions dataset."""

from __future__ import annotations

import argparse
import shutil
import time
import zipfile
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def _sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def prepare_users(raw_file: Path, out_parquet: Path, force: bool = False) -> None:
    """Convert sd254_users.xls (plain UTF-8 CSV without explicit ID) to Parquet."""
    if out_parquet.exists() and not force:
        print(f"[skip] {out_parquet} já existe.")
        return

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
        sql = f"""
        COPY (
            SELECT
                CAST(ROW_NUMBER() OVER () - 1 AS INTEGER) AS user_id,
                NULLIF(TRIM("Person"), '') AS person,
                TRY_CAST("Current Age" AS INTEGER) AS current_age,
                TRY_CAST("Retirement Age" AS INTEGER) AS retirement_age,
                TRY_CAST("Birth Year" AS INTEGER) AS birth_year,
                TRY_CAST("Birth Month" AS INTEGER) AS birth_month,
                NULLIF(TRIM("Gender"), '') AS gender,
                NULLIF(TRIM("City"), '') AS city,
                NULLIF(TRIM("State"), '') AS state,
                NULLIF(TRIM("Zipcode"), '') AS zipcode,
                TRY_CAST("Latitude" AS DOUBLE) AS latitude,
                TRY_CAST("Longitude" AS DOUBLE) AS longitude,
                TRY_CAST(REPLACE(REPLACE("Per Capita Income - Zipcode", '$', ''), ',', '') AS DOUBLE) AS per_capita_income,
                TRY_CAST(REPLACE(REPLACE("Yearly Income - Person", '$', ''), ',', '') AS DOUBLE) AS yearly_income,
                TRY_CAST(REPLACE(REPLACE("Total Debt", '$', ''), ',', '') AS DOUBLE) AS total_debt,
                TRY_CAST("FICO Score" AS INTEGER) AS fico_score,
                TRY_CAST("Num Credit Cards" AS INTEGER) AS num_credit_cards
            FROM read_csv('{_sql_path(raw_file)}', header=true, all_varchar=true, delim=',', quote='"', escape='"')
        ) TO '{_sql_path(out_parquet)}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
        con.execute(sql)
        print(f"[ok] Gerado {out_parquet} ({out_parquet.stat().st_size / 1024:.1f} KB)")
    finally:
        con.close()


def prepare_cards(raw_file: Path, out_parquet: Path, force: bool = False) -> None:
    """Convert sd254_cards.xls (plain UTF-8 CSV) to Parquet without sensitive PAN/CVV fields."""
    if out_parquet.exists() and not force:
        print(f"[skip] {out_parquet} já existe.")
        return

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
        sql = f"""
        COPY (
            SELECT
                TRY_CAST("User" AS INTEGER) AS user_id,
                TRY_CAST("CARD INDEX" AS INTEGER) AS card_id,
                NULLIF(TRIM("Card Brand"), '') AS card_brand,
                NULLIF(TRIM("Card Type"), '') AS card_type,
                NULLIF(TRIM("Has Chip"), '') AS has_chip,
                TRY_CAST("Cards Issued" AS INTEGER) AS cards_issued,
                TRY_CAST(REPLACE(REPLACE("Credit Limit", '$', ''), ',', '') AS DOUBLE) AS credit_limit,
                NULLIF(TRIM("Acct Open Date"), '') AS acct_open_date,
                NULLIF(TRIM("Expires"), '') AS expires,
                TRY_CAST("Year PIN last Changed" AS INTEGER) AS year_pin_last_changed,
                NULLIF(TRIM("Card on Dark Web"), '') AS card_on_dark_web
            FROM read_csv('{_sql_path(raw_file)}', header=true, all_varchar=true, delim=',', quote='"', escape='"')
        ) TO '{_sql_path(out_parquet)}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
        con.execute(sql)
        print(f"[ok] Gerado {out_parquet} ({out_parquet.stat().st_size / 1024:.1f} KB)")
    finally:
        con.close()


def prepare_transactions(raw_zip: Path, out_parquet: Path, force: bool = False) -> None:
    """Extract zipped transactions CSV temporarily and stream-convert to ZSTD Parquet via DuckDB."""
    if out_parquet.exists() and not force:
        print(f"[skip] {out_parquet} já existe.")
        return

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_parquet.parent / "_tmp_transactions.csv"

    t0 = time.perf_counter()
    try:
        with zipfile.ZipFile(raw_zip, "r") as zf:
            csv_members = [info for info in zf.infolist() if info.filename.lower().endswith(".csv")]
            if not csv_members:
                raise FileNotFoundError(f"Nenhum CSV encontrado dentro de {raw_zip}")
            member = csv_members[0]
            print(f"[info] Extraindo {member.filename} ({member.file_size / (1024**3):.2f} GB)...")
            with zf.open(member, "r") as src, open(tmp_csv, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024 * 8)

        print(f"[info] Extração concluída em {time.perf_counter() - t0:.1f}s. Convertendo para Parquet...")
        t1 = time.perf_counter()
        con = duckdb.connect()
        try:
            sql = f"""
            COPY (
                SELECT
                    CAST("User" AS INTEGER) AS user_id,
                    CAST("Card" AS INTEGER) AS card_id,
                    CAST("Year" AS SMALLINT) AS year,
                    CAST("Month" AS TINYINT) AS month,
                    CAST("Day" AS TINYINT) AS day,
                    CAST(SPLIT_PART("Time", ':', 1) AS TINYINT) AS hour,
                    CAST(SPLIT_PART("Time", ':', 2) AS TINYINT) AS minute,
                    make_timestamp(
                        CAST("Year" AS INTEGER),
                        CAST("Month" AS INTEGER),
                        CAST("Day" AS INTEGER),
                        CAST(SPLIT_PART("Time", ':', 1) AS INTEGER),
                        CAST(SPLIT_PART("Time", ':', 2) AS INTEGER),
                        0
                    ) AS tx_timestamp,
                    TRY_CAST(REPLACE(REPLACE("Amount", '$', ''), ',', '') AS DOUBLE) AS amount,
                    NULLIF(TRIM("Use Chip"), '') AS use_chip,
                    NULLIF(TRIM("Merchant Name"), '') AS merchant_name,
                    NULLIF(TRIM("Merchant City"), '') AS merchant_city,
                    NULLIF(TRIM("Merchant State"), '') AS merchant_state,
                    REGEXP_REPLACE(NULLIF(TRIM("Zip"), ''), '\\.0$', '') AS zip,
                    TRY_CAST("MCC" AS INTEGER) AS mcc,
                    NULLIF(TRIM("Errors?"), '') AS errors,
                    CAST(CASE WHEN LOWER(TRIM("Is Fraud?")) = 'yes' THEN 1 ELSE 0 END AS TINYINT) AS is_fraud
                FROM read_csv('{_sql_path(tmp_csv)}', header=true, all_varchar=true, delim=',', quote='"', escape='"')
            ) TO '{_sql_path(out_parquet)}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
            con.execute(sql)
        finally:
            con.close()

        print(
            f"[ok] Gerado {out_parquet} ({out_parquet.stat().st_size / (1024**2):.1f} MB) "
            f"em {time.perf_counter() - t1:.1f}s"
        )
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink()
            print("[cleanup] Arquivo temporário _tmp_transactions.csv removido.")


def validate_processed(processed_dir: Path) -> None:
    """Validate row counts, critical non-null fields, and 100% join coverage."""
    tx_path = _sql_path(processed_dir / "transactions.parquet")
    cards_path = _sql_path(processed_dir / "cards.parquet")
    users_path = _sql_path(processed_dir / "users.parquet")

    con = duckdb.connect()
    try:
        n_users = con.execute(f"SELECT COUNT(*) FROM read_parquet('{users_path}')").fetchone()[0]
        n_cards = con.execute(f"SELECT COUNT(*) FROM read_parquet('{cards_path}')").fetchone()[0]
        tx_stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS n_tx,
                SUM(CASE WHEN amount IS NULL THEN 1 ELSE 0 END) AS null_amount,
                SUM(CASE WHEN tx_timestamp IS NULL THEN 1 ELSE 0 END) AS null_ts,
                SUM(CASE WHEN is_fraud IS NULL THEN 1 ELSE 0 END) AS null_fraud,
                SUM(is_fraud) AS n_fraud,
                MIN(tx_timestamp) AS min_ts,
                MAX(tx_timestamp) AS max_ts
            FROM read_parquet('{tx_path}')
            """
        ).fetchone()
        n_tx, null_amount, null_ts, null_fraud, n_fraud, min_ts, max_ts = tx_stats

        join_stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN u.user_id IS NOT NULL THEN 1 ELSE 0 END) AS matched_users,
                SUM(CASE WHEN c.card_id IS NOT NULL THEN 1 ELSE 0 END) AS matched_cards
            FROM read_parquet('{tx_path}') t
            LEFT JOIN read_parquet('{users_path}') u
                ON t.user_id = u.user_id
            LEFT JOIN read_parquet('{cards_path}') c
                ON t.user_id = c.user_id AND t.card_id = c.card_id
            """
        ).fetchone()
        total_j, matched_users, matched_cards = join_stats

        print("=== Validação dos Arquivos Parquet ===")
        print(f"users.parquet       : {n_users:,} registros")
        print(f"cards.parquet       : {n_cards:,} registros")
        print(f"transactions.parquet: {n_tx:,} registros | fraudes: {n_fraud:,} ({n_fraud / n_tx * 100:.4f}%)")
        print(f"Período             : {min_ts} -> {max_ts}")
        print(f"Nulos críticos      : amount={null_amount}, tx_timestamp={null_ts}, is_fraud={null_fraud}")
        print(
            f"Cobertura de join   : users={matched_users / total_j * 100:.4f}% "
            f"| cards={matched_cards / total_j * 100:.4f}%"
        )

        assert n_users == 2000, f"Esperado 2000 usuários, obtido {n_users}"
        assert n_cards == 6146, f"Esperado 6146 cartões, obtido {n_cards}"
        assert n_tx > 20_000_000, f"Esperado >20M transações, obtido {n_tx}"
        assert null_amount == 0 and null_ts == 0 and null_fraud == 0, "Encontrados nulos em colunas críticas!"
        assert matched_users == total_j, f"Join com users incompleto: {matched_users}/{total_j}"
        assert matched_cards == total_j, f"Join com cards incompleto: {matched_cards}/{total_j}"
        print("[ok] Todas as asserções de integridade passaram com sucesso.")
    finally:
        con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara e valida os arquivos Parquet da base IBM.")
    parser.add_argument("--force", action="store_true", help="Reprocessa os arquivos Parquet mesmo se já existirem.")
    args = parser.parse_args()

    prepare_users(RAW_DIR / "sd254_users.xls", PROCESSED_DIR / "users.parquet", force=args.force)
    prepare_cards(RAW_DIR / "sd254_cards.xls", PROCESSED_DIR / "cards.parquet", force=args.force)
    prepare_transactions(
        RAW_DIR / "credit_card_transactions-ibm_v2.csv.zip",
        PROCESSED_DIR / "transactions.parquet",
        force=args.force,
    )
    validate_processed(PROCESSED_DIR)


if __name__ == "__main__":
    main()
