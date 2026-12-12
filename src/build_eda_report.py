"""Gera o Relatório HTML Interativo de EDA inicial da base IBM Credit Card Transactions."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from jinja2 import Template
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUT_HTML = REPORTS_DIR / "eda_inicial_fraude_ibm.html"

MCC_LABELS: dict[int, str] = {
    3000: "Companhias Aéreas (United)",
    3359: "Aluguel de Carros",
    3504: "Hotéis / Resorts (Hilton)",
    3509: "Hotéis / Hospedagem (Marriott)",
    3640: "Hotéis / Hospedagem",
    3771: "Hotéis / Hospedagem",
    3780: "Serviços de Informática / Viagem",
    4111: "Transporte Suburbano / Balsa",
    4112: "Ferrovias de Passageiros",
    4121: "Táxis e Limusines",
    4131: "Linhas de Ônibus",
    4214: "Frete e Entregas",
    4411: "Cruzeiros Marítimos",
    4511: "Companhias Aéreas",
    4722: "Agências de Viagens",
    4784: "Pedágios e Taxas Rodoviárias",
    4812: "Equipamentos de Telecom",
    4814: "Serviços de Telecomunicações",
    4829: "Transferência de Dinheiro (Wire)",
    4899: "TV a Cabo / Streaming",
    4900: "Utilidades (Água, Luz, Gás)",
    5045: "Computadores e Periféricos",
    5192: "Livros e Periódicos (Atacado)",
    5200: "Materiais de Construção / Casa",
    5211: "Madeireiras e Materiais de Construção",
    5251: "Ferragens (Hardware Stores)",
    5261: "Jardinagem e Paisagismo",
    5300: "Clubes de Compras / Atacarejo",
    5310: "Lojas de Desconto",
    5311: "Lojas de Departamento",
    5331: "Lojas de Variedades",
    5399: "Mercadorias Gerais",
    5411: "Supermercados e Mercearias",
    5422: "Açougues e Peixarias",
    5441: "Doces e Confeitarias",
    5451: "Laticínios",
    5462: "Padarias",
    5499: "Lojas de Conveniência / Alimentos",
    5511: "Concessionárias de Veículos",
    5533: "Autopeças e Acessórios",
    5541: "Postos de Combustível",
    5542: "Bombas Automáticas de Combustível",
    5611: "Vestuário Masculino",
    5621: "Vestuário Feminino",
    5631: "Acessórios Femininos",
    5641: "Vestuário Infantil",
    5651: "Vestuário Familiar",
    5661: "Lojas de Calçados",
    5681: "Peles e Casacos",
    5691: "Lojas de Roupas e Acessórios",
    5699: "Vestuário Diverso",
    5712: "Móveis e Decoração",
    5714: "Cortinas e Estofados",
    5719: "Artigos para o Lar",
    5722: "Eletrodomésticos",
    5732: "Lojas de Eletrônicos",
    5733: "Instrumentos Musicais",
    5734: "Softwares de Computador",
    5735: "Lojas de Música / Discos",
    5811: "Buffet e Catering",
    5812: "Restaurantes",
    5813: "Bares e Casas Noturnas",
    5814: "Fast Food",
    5912: "Farmácias e Drogarias",
    5921: "Lojas de Bebidas",
    5931: "Brechós e Artigos Usados",
    5941: "Artigos Esportivos",
    5942: "Livrarias",
    5943: "Papelarias e Escritório",
    5944: "Joalherias e Relojoarias",
    5945: "Brinquedos e Jogos",
    5946: "Artigos Fotográficos",
    5947: "Presentes e Lembranças",
    5948: "Malas e Artigos de Couro",
    5949: "Tecidos e Armarinhos",
    5964: "Vendas por Catálogo",
    5965: "Catálogo e Varejo Combinados",
    5967: "Marketing Direto / Telemarketing",
    5968: "Assinaturas e Continuidade",
    5969: "Varejo Direto",
    5970: "Lojas de Arte e Suprimentos",
    5971: "Galerias de Arte",
    5976: "Artigos Ortopédicos",
    5977: "Cosméticos",
    5992: "Floriculturas",
    5993: "Tabacarias",
    5994: "Bancas de Jornais",
    5995: "Pet Shops",
    5999: "Varejo Especializado Diverso",
    7011: "Hotéis e Motéis",
    7012: "Timeshares",
    7210: "Lavanderias e Tinturarias",
    7216: "Lavagem a Seco",
    7230: "Salões de Beleza e Barbearias",
    7299: "Serviços Pessoais Diversos",
    7311: "Publicidade",
    7399: "Serviços Empresariais",
    7512: "Aluguel de Automóveis",
    7523: "Estacionamentos e Garagens",
    7531: "Funilaria Automotiva",
    7538: "Oficinas Automotivas",
    7542: "Lava-Rápidos",
    7629: "Reparo de Eletrônicos",
    7801: "Apostas / Jogos Governamentais",
    7832: "Cinemas",
    7841: "Locadoras de Vídeo / Mídia",
    7922: "Teatros e Ingressos",
    7933: "Boliche",
    7991: "Atrações Turísticas",
    7995: "Apostas / Cassinos",
    7996: "Parques de Diversão",
    7997: "Clubes e Academias",
    7999: "Recreação e Lazer",
    8011: "Médicos",
    8021: "Dentistas",
    8041: "Quiropraxia",
    8042: "Optometristas",
    8043: "Óticas",
    8062: "Hospitais",
    8099: "Serviços Médicos / Saúde",
    8111: "Serviços Jurídicos",
    8299: "Escolas e Educação",
    8398: "Organizações Beneficentes",
    8699: "Associações",
    8999: "Serviços Profissionais",
    9399: "Serviços Governamentais",
}


def _sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def mcc_label(code: Any) -> str:
    if code is None or (isinstance(code, float) and math.isnan(code)):
        return "Sem MCC"
    c = int(code)
    desc = MCC_LABELS.get(c)
    return f"{c} · {desc}" if desc else f"MCC {c}"


def fmt_int(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "0"
    return f"{int(round(float(val))):,}".replace(",", ".")


def fmt_money(val: Any, decimals: int = 2) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "US$ 0,00"
    v = float(val)
    s = f"{abs(v):,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"-US$ {s}" if v < 0 else f"US$ {s}"


def fmt_money_compact(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "US$ 0"
    v = float(val)
    sign = "-" if v < 0 else ""
    av = abs(v)
    if av >= 1e9:
        return f"{sign}US$ {av / 1e9:.2f} bi".replace(".", ",")
    if av >= 1e6:
        return f"{sign}US$ {av / 1e6:.2f} mi".replace(".", ",")
    if av >= 1e3:
        return f"{sign}US$ {av / 1e3:.1f} mil".replace(".", ",")
    return f"{sign}US$ {av:.2f}".replace(".", ",")


def fmt_pct(val: Any, decimals: int = 2) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "0,00%"
    return f"{float(val):.{decimals}f}%".replace(".", ",")


def fmt_bps(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "0,0 bps"
    return f"{float(val):.1f} bps".replace(".", ",")


def base_layout(height: int = 400, margin: dict[str, int] | None = None) -> dict[str, Any]:
    return {
        "template": "plotly_white",
        "height": height,
        "margin": margin or {"l": 55, "r": 35, "t": 45, "b": 48},
        "font": {"family": "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", "size": 12, "color": "#1e293b"},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(248,250,252,0.7)",
        "hoverlabel": {"bgcolor": "#0f172a", "font": {"color": "#f8fafc", "size": 12}},
    }


def fig_to_div(fig: go.Figure, div_id: str) -> str:
    return pio.to_html(
        fig,
        include_plotlyjs=False,
        full_html=False,
        div_id=div_id,
        config={"responsive": True, "displaylogo": False},
    )


def profile_table(con: duckdb.DuckDBPyConnection, parquet_path: Path, approx_distinct: bool = False) -> list[dict[str, Any]]:
    p = _sql_path(parquet_path)
    desc_rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{p}')").fetchall()
    total_rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{p}')").fetchone()[0]

    exprs = []
    for col_name, _, _, _, _, _ in desc_rows:
        qcol = '"' + col_name.replace('"', '""') + '"'
        distinct_fn = f"APPROX_COUNT_DISTINCT({qcol})" if approx_distinct else f"COUNT(DISTINCT {qcol})"
        exprs.append(f"SUM(CASE WHEN {qcol} IS NULL THEN 1 ELSE 0 END)")
        exprs.append(distinct_fn)

    stats = con.execute(f"SELECT {', '.join(exprs)} FROM read_parquet('{p}')").fetchone()
    rows = []
    for idx, (col_name, col_type, _, _, _, _) in enumerate(desc_rows):
        null_cnt = int(stats[idx * 2] or 0)
        card = int(stats[idx * 2 + 1] or 0)
        null_pct = (null_cnt / total_rows * 100.0) if total_rows else 0.0
        rows.append(
            {
                "column": col_name,
                "dtype": col_type,
                "null_count": fmt_int(null_cnt),
                "null_pct": fmt_pct(null_pct, 2),
                "null_pct_num": null_pct,
                "cardinality": fmt_int(card),
            }
        )
    return rows


def collect_analytics(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    tx_p = _sql_path(PROCESSED_DIR / "transactions.parquet")
    cards_p = _sql_path(PROCESSED_DIR / "cards.parquet")
    users_p = _sql_path(PROCESSED_DIR / "users.parquet")

    con.execute(f"CREATE OR REPLACE VIEW tx AS SELECT * FROM read_parquet('{tx_p}');")
    con.execute(f"CREATE OR REPLACE VIEW cards AS SELECT * FROM read_parquet('{cards_p}');")
    con.execute(f"CREATE OR REPLACE VIEW users AS SELECT * FROM read_parquet('{users_p}');")

    kpis = con.execute(
        """
        SELECT
            COUNT(*) AS total_tx,
            SUM(is_fraud) AS total_frauds,
            SUM(CASE WHEN amount > 0 THEN amount ELSE 0 END) AS pos_volume,
            SUM(CASE WHEN amount < 0 THEN amount ELSE 0 END) AS neg_volume,
            SUM(CASE WHEN amount > 0 AND is_fraud = 1 THEN amount ELSE 0 END) AS pos_fraud_volume,
            SUM(CASE WHEN amount < 0 AND is_fraud = 1 THEN amount ELSE 0 END) AS neg_fraud_volume,
            SUM(CASE WHEN amount < 0 THEN 1 ELSE 0 END) AS neg_count,
            SUM(CASE WHEN amount < 0 AND is_fraud = 1 THEN 1 ELSE 0 END) AS neg_fraud_count,
            AVG(CASE WHEN amount > 0 AND is_fraud = 0 THEN amount END) AS avg_legit_pos,
            AVG(CASE WHEN amount > 0 AND is_fraud = 1 THEN amount END) AS avg_fraud_pos,
            MEDIAN(CASE WHEN amount > 0 AND is_fraud = 0 THEN amount END) AS med_legit_pos,
            MEDIAN(CASE WHEN amount > 0 AND is_fraud = 1 THEN amount END) AS med_fraud_pos,
            MIN(tx_timestamp) AS min_ts,
            MAX(tx_timestamp) AS max_ts,
            COUNT(DISTINCT user_id) AS active_users,
            COUNT(DISTINCT (user_id, card_id)) AS active_cards,
            SUM(CASE WHEN merchant_city = 'ONLINE' THEN 1 ELSE 0 END) AS online_city_count,
            SUM(CASE WHEN merchant_city = 'ONLINE' AND merchant_state IS NULL THEN 1 ELSE 0 END) AS online_null_state,
            SUM(CASE WHEN merchant_city = 'ONLINE' AND zip IS NULL THEN 1 ELSE 0 END) AS online_null_zip
        FROM tx
        """
    ).fetchone()

    keys = [
        "total_tx", "total_frauds", "pos_volume", "neg_volume",
        "pos_fraud_volume", "neg_fraud_volume", "neg_count", "neg_fraud_count",
        "avg_legit_pos", "avg_fraud_pos", "med_legit_pos", "med_fraud_pos",
        "min_ts", "max_ts", "active_users", "active_cards",
        "online_city_count", "online_null_state", "online_null_zip",
    ]
    kpi_dict = dict(zip(keys, kpis))

    join_check = con.execute(
        """
        SELECT
            COUNT(*) AS total,
            SUM(CASE WHEN u.user_id IS NOT NULL THEN 1 ELSE 0 END) AS matched_users,
            SUM(CASE WHEN c.card_id IS NOT NULL THEN 1 ELSE 0 END) AS matched_cards
        FROM tx t
        LEFT JOIN users u ON t.user_id = u.user_id
        LEFT JOIN cards c ON t.user_id = c.user_id AND t.card_id = c.card_id
        """
    ).fetchone()
    kpi_dict["join_total"] = int(join_check[0])
    kpi_dict["join_users_pct"] = float(join_check[1]) / float(join_check[0]) * 100.0
    kpi_dict["join_cards_pct"] = float(join_check[2]) / float(join_check[0]) * 100.0

    dark_web_df = con.execute(
        """
        SELECT
            COALESCE(c.card_on_dark_web, 'N/A') AS card_on_dark_web,
            COUNT(DISTINCT (c.user_id, c.card_id)) AS n_cards,
            COUNT(t.user_id) AS n_tx,
            COALESCE(SUM(t.is_fraud), 0) AS n_frauds
        FROM cards c
        LEFT JOIN tx t ON c.user_id = t.user_id AND c.card_id = t.card_id
        GROUP BY 1
        ORDER BY n_cards DESC
        """
    ).fetchdf()

    annual_df = con.execute(
        """
        SELECT
            year,
            COUNT(*) AS n_tx,
            SUM(is_fraud) AS n_frauds,
            SUM(is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct,
            SUM(CASE WHEN amount > 0 THEN amount ELSE 0 END) AS pos_volume,
            SUM(CASE WHEN amount > 0 AND is_fraud = 1 THEN amount ELSE 0 END) AS pos_fraud_volume
        FROM tx
        GROUP BY year
        ORDER BY year
        """
    ).fetchdf()

    max_year = int(annual_df["year"].max())
    min_recent_year = max_year - 5
    monthly_df = con.execute(
        f"""
        SELECT
            STRFTIME(DATE_TRUNC('month', tx_timestamp), '%Y-%m') AS ym,
            COUNT(*) AS n_tx,
            SUM(is_fraud) AS n_frauds,
            SUM(is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct
        FROM tx
        WHERE year >= {min_recent_year}
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchdf()

    chip_df = con.execute(
        """
        SELECT
            COALESCE(use_chip, 'Desconhecido') AS use_chip,
            COUNT(*) AS n_tx,
            SUM(is_fraud) AS n_frauds,
            SUM(is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct,
            SUM(CASE WHEN amount > 0 AND is_fraud = 1 THEN amount ELSE 0 END) AS fraud_amount
        FROM tx
        GROUP BY 1
        ORDER BY n_tx DESC
        """
    ).fetchdf()

    amount_df = con.execute(
        """
        SELECT
            bucket_order,
            bucket_label,
            COUNT(*) AS n_tx,
            SUM(is_fraud) AS n_frauds,
            SUM(is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct,
            SUM(CASE WHEN is_fraud = 1 THEN ABS(amount) ELSE 0 END) AS fraud_abs_amount
        FROM (
            SELECT
                amount,
                is_fraud,
                CASE
                    WHEN amount < 0 THEN 1
                    WHEN amount < 10 THEN 2
                    WHEN amount < 50 THEN 3
                    WHEN amount < 100 THEN 4
                    WHEN amount < 250 THEN 5
                    WHEN amount < 500 THEN 6
                    WHEN amount < 1000 THEN 7
                    ELSE 8
                END AS bucket_order,
                CASE
                    WHEN amount < 0 THEN '< US$ 0 (Estorno)'
                    WHEN amount < 10 THEN 'US$ 0 - 10'
                    WHEN amount < 50 THEN 'US$ 10 - 50'
                    WHEN amount < 100 THEN 'US$ 50 - 100'
                    WHEN amount < 250 THEN 'US$ 100 - 250'
                    WHEN amount < 500 THEN 'US$ 250 - 500'
                    WHEN amount < 1000 THEN 'US$ 500 - 1.000'
                    ELSE '> US$ 1.000'
                END AS bucket_label
            FROM tx
        ) s
        GROUP BY 1, 2
        ORDER BY 1
        """
    ).fetchdf()

    heatmap_df = con.execute(
        """
        SELECT
            ISODOW(tx_timestamp) AS dow,
            hour,
            COUNT(*) AS n_tx,
            SUM(is_fraud) AS n_frauds,
            SUM(is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct
        FROM tx
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    ).fetchdf()

    geo_df = con.execute(
        """
        SELECT
            CASE
                WHEN t.merchant_city = 'ONLINE' THEN 'ONLINE'
                WHEN t.merchant_state IS NULL THEN 'Sem Estado (Físico)'
                WHEN LENGTH(t.merchant_state) > 2 THEN 'Internacional'
                WHEN t.merchant_state = u.state THEN 'Mesmo Estado do Cliente'
                ELSE 'Outro Estado (EUA)'
            END AS geo_segment,
            COUNT(*) AS n_tx,
            SUM(t.is_fraud) AS n_frauds,
            SUM(t.is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct
        FROM tx t
        JOIN users u ON t.user_id = u.user_id
        GROUP BY 1
        ORDER BY n_tx DESC
        """
    ).fetchdf()

    intl_top_df = con.execute(
        """
        SELECT
            merchant_state AS country,
            COUNT(*) AS n_tx,
            SUM(is_fraud) AS n_frauds,
            SUM(is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct
        FROM tx
        WHERE merchant_state IS NOT NULL AND LENGTH(merchant_state) > 2
        GROUP BY 1
        ORDER BY n_frauds DESC
        LIMIT 10
        """
    ).fetchdf()

    mcc_vol_df = con.execute(
        """
        SELECT
            mcc,
            COUNT(*) AS n_tx,
            SUM(is_fraud) AS n_frauds,
            SUM(is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct
        FROM tx
        GROUP BY 1
        ORDER BY n_frauds DESC
        LIMIT 15
        """
    ).fetchdf()

    mcc_rate_df = con.execute(
        """
        SELECT
            mcc,
            COUNT(*) AS n_tx,
            SUM(is_fraud) AS n_frauds,
            SUM(is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct
        FROM tx
        GROUP BY 1
        HAVING COUNT(*) >= 5000
        ORDER BY fraud_rate_pct DESC
        LIMIT 15
        """
    ).fetchdf()

    err_summary_df = con.execute(
        """
        SELECT
            CASE WHEN errors IS NULL THEN 'Sem Erro' ELSE 'Com Erro' END AS err_flag,
            COUNT(*) AS n_tx,
            SUM(is_fraud) AS n_frauds,
            SUM(is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct
        FROM tx
        GROUP BY 1
        ORDER BY 1 DESC
        """
    ).fetchdf()

    err_types_df = con.execute(
        """
        SELECT
            TRIM(err_item) AS error_type,
            COUNT(*) AS n_tx,
            SUM(is_fraud) AS n_frauds,
            SUM(is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct
        FROM (
            SELECT
                is_fraud,
                UNNEST(STRING_SPLIT(errors, ',')) AS err_item
            FROM tx
            WHERE errors IS NOT NULL
        ) s
        WHERE TRIM(err_item) <> ''
        GROUP BY 1
        ORDER BY n_tx DESC
        """
    ).fetchdf()

    card_brand_type_df = con.execute(
        """
        SELECT
            c.card_brand,
            c.card_type,
            COUNT(*) AS n_tx,
            SUM(t.is_fraud) AS n_frauds,
            SUM(t.is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct
        FROM tx t
        JOIN cards c ON t.user_id = c.user_id AND t.card_id = c.card_id
        GROUP BY 1, 2
        ORDER BY fraud_rate_pct DESC
        """
    ).fetchdf()

    has_chip_df = con.execute(
        """
        SELECT
            COALESCE(c.has_chip, 'N/A') AS has_chip,
            COUNT(*) AS n_tx,
            SUM(t.is_fraud) AS n_frauds,
            SUM(t.is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct
        FROM tx t
        JOIN cards c ON t.user_id = c.user_id AND t.card_id = c.card_id
        GROUP BY 1
        ORDER BY n_tx DESC
        """
    ).fetchdf()

    limit_ratio_df = con.execute(
        """
        SELECT
            bucket_order,
            bucket_label,
            COUNT(*) AS n_tx,
            SUM(is_fraud) AS n_frauds,
            SUM(is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct
        FROM (
            SELECT
                t.is_fraud,
                CASE
                    WHEN t.amount / c.credit_limit < 0.005 THEN 1
                    WHEN t.amount / c.credit_limit < 0.01 THEN 2
                    WHEN t.amount / c.credit_limit < 0.025 THEN 3
                    WHEN t.amount / c.credit_limit < 0.05 THEN 4
                    WHEN t.amount / c.credit_limit < 0.10 THEN 5
                    WHEN t.amount / c.credit_limit < 0.25 THEN 6
                    ELSE 7
                END AS bucket_order,
                CASE
                    WHEN t.amount / c.credit_limit < 0.005 THEN '< 0,5%'
                    WHEN t.amount / c.credit_limit < 0.01 THEN '0,5% - 1%'
                    WHEN t.amount / c.credit_limit < 0.025 THEN '1% - 2,5%'
                    WHEN t.amount / c.credit_limit < 0.05 THEN '2,5% - 5%'
                    WHEN t.amount / c.credit_limit < 0.10 THEN '5% - 10%'
                    WHEN t.amount / c.credit_limit < 0.25 THEN '10% - 25%'
                    ELSE '> 25%'
                END AS bucket_label
            FROM tx t
            JOIN cards c ON t.user_id = c.user_id AND t.card_id = c.card_id
            WHERE t.amount > 0 AND c.credit_limit > 0
        ) s
        GROUP BY 1, 2
        ORDER BY 1
        """
    ).fetchdf()

    fico_df = con.execute(
        """
        SELECT
            bucket_order,
            bucket_label,
            COUNT(*) AS n_tx,
            SUM(is_fraud) AS n_frauds,
            SUM(is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct
        FROM (
            SELECT
                t.is_fraud,
                CASE
                    WHEN u.fico_score < 580 THEN 1
                    WHEN u.fico_score < 670 THEN 2
                    WHEN u.fico_score < 740 THEN 3
                    WHEN u.fico_score < 800 THEN 4
                    ELSE 5
                END AS bucket_order,
                CASE
                    WHEN u.fico_score < 580 THEN '< 580 (Baixo)'
                    WHEN u.fico_score < 670 THEN '580 - 669 (Regular)'
                    WHEN u.fico_score < 740 THEN '670 - 739 (Bom)'
                    WHEN u.fico_score < 800 THEN '740 - 799 (Muito Bom)'
                    ELSE '800+ (Excelente)'
                END AS bucket_label
            FROM tx t
            JOIN users u ON t.user_id = u.user_id
        ) s
        GROUP BY 1, 2
        ORDER BY 1
        """
    ).fetchdf()

    income_df = con.execute(
        """
        SELECT
            bucket_order,
            bucket_label,
            COUNT(*) AS n_tx,
            SUM(is_fraud) AS n_frauds,
            SUM(is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct
        FROM (
            SELECT
                t.is_fraud,
                CASE
                    WHEN u.yearly_income < 30000 THEN 1
                    WHEN u.yearly_income < 50000 THEN 2
                    WHEN u.yearly_income < 75000 THEN 3
                    WHEN u.yearly_income < 100000 THEN 4
                    ELSE 5
                END AS bucket_order,
                CASE
                    WHEN u.yearly_income < 30000 THEN '< US$ 30k'
                    WHEN u.yearly_income < 50000 THEN 'US$ 30k - 50k'
                    WHEN u.yearly_income < 75000 THEN 'US$ 50k - 75k'
                    WHEN u.yearly_income < 100000 THEN 'US$ 75k - 100k'
                    ELSE '> US$ 100k'
                END AS bucket_label
            FROM tx t
            JOIN users u ON t.user_id = u.user_id
        ) s
        GROUP BY 1, 2
        ORDER BY 1
        """
    ).fetchdf()

    velocity_df = con.execute(
        """
        WITH diffs AS (
            SELECT
                is_fraud,
                EPOCH(tx_timestamp - LAG(tx_timestamp) OVER (PARTITION BY user_id, card_id ORDER BY tx_timestamp)) / 60.0 AS mins_since_prev
            FROM tx
        )
        SELECT
            CASE
                WHEN mins_since_prev IS NULL THEN 'Primeira tx do cartão'
                WHEN mins_since_prev <= 15 THEN '<= 15 min'
                WHEN mins_since_prev <= 60 THEN '15 - 60 min'
                WHEN mins_since_prev <= 360 THEN '1 - 6 horas'
                WHEN mins_since_prev <= 1440 THEN '6 - 24 horas'
                ELSE '> 24 horas'
            END AS vel_bucket,
            CASE
                WHEN mins_since_prev IS NULL THEN 6
                WHEN mins_since_prev <= 15 THEN 1
                WHEN mins_since_prev <= 60 THEN 2
                WHEN mins_since_prev <= 360 THEN 3
                WHEN mins_since_prev <= 1440 THEN 4
                ELSE 5
            END AS bucket_order,
            COUNT(*) AS n_tx,
            SUM(is_fraud) AS n_frauds,
            SUM(is_fraud) * 100.0 / COUNT(*) AS fraud_rate_pct
        FROM diffs
        GROUP BY 1, 2
        ORDER BY 2
        """
    ).fetchdf()

    return {
        "kpis": kpi_dict,
        "schema_tx": profile_table(con, PROCESSED_DIR / "transactions.parquet", approx_distinct=True),
        "schema_cards": profile_table(con, PROCESSED_DIR / "cards.parquet", approx_distinct=False),
        "schema_users": profile_table(con, PROCESSED_DIR / "users.parquet", approx_distinct=False),
        "dark_web_df": dark_web_df,
        "annual_df": annual_df,
        "monthly_df": monthly_df,
        "min_recent_year": min_recent_year,
        "max_year": max_year,
        "chip_df": chip_df,
        "amount_df": amount_df,
        "heatmap_df": heatmap_df,
        "geo_df": geo_df,
        "intl_top_df": intl_top_df,
        "mcc_vol_df": mcc_vol_df,
        "mcc_rate_df": mcc_rate_df,
        "err_summary_df": err_summary_df,
        "err_types_df": err_types_df,
        "card_brand_type_df": card_brand_type_df,
        "has_chip_df": has_chip_df,
        "limit_ratio_df": limit_ratio_df,
        "fico_df": fico_df,
        "income_df": income_df,
        "velocity_df": velocity_df,
    }


def build_charts(data: dict[str, Any]) -> dict[str, str]:
    charts: dict[str, str] = {}

    # 1. Série Anual (Dual Axis)
    ann = data["annual_df"]
    fig1 = make_subplots(specs=[[{"secondary_y": True}]])
    fig1.add_trace(
        go.Bar(
            x=ann["year"].astype(int).tolist(),
            y=ann["n_tx"].astype(int).tolist(),
            name="Transações",
            marker_color="#3b82f6",
            opacity=0.82,
            hovertemplate="Ano %{x}<br>Transações: %{y:,}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig1.add_trace(
        go.Scatter(
            x=ann["year"].astype(int).tolist(),
            y=ann["fraud_rate_pct"].astype(float).tolist(),
            name="Taxa de Fraude (%)",
            mode="lines+markers",
            line={"color": "#ef4444", "width": 3},
            marker={"size": 7},
            hovertemplate="Ano %{x}<br>Taxa de Fraude: %{y:.3f}%<extra></extra>",
        ),
        secondary_y=True,
    )
    fig1.update_layout(**base_layout(380), title="Volume Anual de Transações vs Taxa de Fraude (%)", legend={"orientation": "h", "y": 1.12})
    fig1.update_yaxes(title_text="Qtd. Transações", secondary_y=False)
    fig1.update_yaxes(title_text="Taxa de Fraude (%)", secondary_y=True, ticksuffix="%")
    charts["annual"] = fig_to_div(fig1, "chart_annual")

    # 2. Série Mensal (Últimos 6 anos com Rangeslider)
    mon = data["monthly_df"]
    fig2 = make_subplots(specs=[[{"secondary_y": True}]])
    fig2.add_trace(
        go.Bar(
            x=mon["ym"].tolist(),
            y=mon["n_frauds"].astype(int).tolist(),
            name="Qtd. Fraudes",
            marker_color="#f97316",
            opacity=0.8,
            hovertemplate="%{x}<br>Fraudes: %{y:,}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig2.add_trace(
        go.Scatter(
            x=mon["ym"].tolist(),
            y=mon["fraud_rate_pct"].astype(float).tolist(),
            name="Taxa de Fraude (%)",
            mode="lines+markers",
            line={"color": "#dc2626", "width": 2.5},
            marker={"size": 5},
            hovertemplate="%{x}<br>Taxa: %{y:.3f}%<extra></extra>",
        ),
        secondary_y=True,
    )
    fig2.update_layout(
        **base_layout(410, {"l": 55, "r": 45, "t": 55, "b": 40}),
        title=f"Série Mensal de Fraudes ({data['min_recent_year']}–{data['max_year']})",
        legend={"orientation": "h", "y": 1.13},
        xaxis={"rangeslider": {"visible": True}, "type": "category"},
    )
    fig2.update_yaxes(title_text="Qtd. Fraudes", secondary_y=False)
    fig2.update_yaxes(title_text="Taxa de Fraude (%)", secondary_y=True, ticksuffix="%")
    charts["monthly"] = fig_to_div(fig2, "chart_monthly")

    # 3. Canal (use_chip)
    ch = data["chip_df"].copy()
    tot_tx = ch["n_tx"].sum()
    tot_fr = ch["n_frauds"].sum()
    ch["share_tx"] = ch["n_tx"] / tot_tx * 100.0
    ch["share_fr"] = ch["n_frauds"] / tot_fr * 100.0

    fig3 = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Participação: Volume vs Fraudes (%)", "Taxa de Fraude por Canal (%)"),
    )
    fig3.add_trace(
        go.Bar(name="% das Transações", x=ch["use_chip"].tolist(), y=ch["share_tx"].tolist(), marker_color="#64748b"),
        row=1, col=1,
    )
    fig3.add_trace(
        go.Bar(name="% das Fraudes", x=ch["use_chip"].tolist(), y=ch["share_fr"].tolist(), marker_color="#ef4444"),
        row=1, col=1,
    )
    fig3.add_trace(
        go.Bar(
            name="Taxa de Fraude (%)",
            x=ch["use_chip"].tolist(),
            y=ch["fraud_rate_pct"].tolist(),
            marker_color="#0f172a",
            text=[f"{v:.3f}%" for v in ch["fraud_rate_pct"]],
            textposition="outside",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig3.update_layout(**base_layout(380), barmode="group", legend={"orientation": "h", "y": 1.15})
    fig3.update_yaxes(ticksuffix="%")
    charts["channel"] = fig_to_div(fig3, "chart_channel")

    # 4. Faixas de Valor (amount)
    am = data["amount_df"]
    fig4 = make_subplots(specs=[[{"secondary_y": True}]])
    fig4.add_trace(
        go.Bar(
            x=am["bucket_label"].tolist(),
            y=am["fraud_abs_amount"].astype(float).tolist(),
            name="Volume Fraudado (US$)",
            marker_color="#0ea5e9",
            opacity=0.8,
            hovertemplate="%{x}<br>Volume Fraudado: US$ %{y:,.0f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig4.add_trace(
        go.Scatter(
            x=am["bucket_label"].tolist(),
            y=am["fraud_rate_pct"].astype(float).tolist(),
            name="Taxa de Fraude (%)",
            mode="lines+markers+text",
            text=[f"{v:.2f}%" for v in am["fraud_rate_pct"]],
            textposition="top center",
            line={"color": "#dc2626", "width": 3},
            marker={"size": 8},
        ),
        secondary_y=True,
    )
    fig4.update_layout(**base_layout(400), title="Taxa de Fraude (%) e Volume Financeiro Fraudado por Faixa de Valor", legend={"orientation": "h", "y": 1.12})
    fig4.update_yaxes(title_text="Volume Fraudado (US$)", secondary_y=False)
    fig4.update_yaxes(title_text="Taxa de Fraude (%)", secondary_y=True, ticksuffix="%")
    charts["amount"] = fig_to_div(fig4, "chart_amount")

    # 5. Heatmap Hora x Dia da Semana
    hm = data["heatmap_df"]
    dow_names = {1: "Seg", 2: "Ter", 3: "Qua", 4: "Qui", 5: "Sex", 6: "Sáb", 7: "Dom"}
    piv = hm.pivot(index="dow", columns="hour", values="fraud_rate_pct").reindex(index=[1, 2, 3, 4, 5, 6, 7], columns=list(range(24)))
    piv_fr = hm.pivot(index="dow", columns="hour", values="n_frauds").reindex(index=[1, 2, 3, 4, 5, 6, 7], columns=list(range(24)))
    y_labels = [dow_names[d] for d in piv.index]
    x_labels = [f"{h:02d}h" for h in piv.columns]
    custom_text = [
        [
            f"{y_labels[r]} {x_labels[c]}<br>Taxa: {piv.iloc[r, c]:.3f}%<br>Fraudes: {int(piv_fr.iloc[r, c]):,}"
            for c in range(24)
        ]
        for r in range(7)
    ]
    fig5 = go.Figure(
        data=go.Heatmap(
            z=piv.values.tolist(),
            x=x_labels,
            y=y_labels,
            colorscale="YlOrRd",
            colorbar={"title": "Taxa (%)"},
            text=custom_text,
            hoverinfo="text",
        )
    )
    fig5.update_layout(**base_layout(360), title="Heatmap de Taxa de Fraude (%) — Hora do Dia × Dia da Semana")
    charts["heatmap"] = fig_to_div(fig5, "chart_heatmap")

    # 6. Geografia da Transação + Top 10 Estrangeiros
    geo = data["geo_df"].copy()
    geo["share_tx"] = geo["n_tx"] / geo["n_tx"].sum() * 100.0
    geo["share_fr"] = geo["n_frauds"] / geo["n_frauds"].sum() * 100.0
    intl = data["intl_top_df"].sort_values("n_frauds", ascending=True)

    fig6 = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Segmento Geográfico: Taxa de Fraude (%)", "Top 10 Destinos Internacionais por Qtd. de Fraudes"),
        column_widths=[0.52, 0.48],
    )
    fig6.add_trace(
        go.Bar(
            x=geo["geo_segment"].tolist(),
            y=geo["fraud_rate_pct"].tolist(),
            marker_color=["#ef4444" if r > 0.5 else "#3b82f6" for r in geo["fraud_rate_pct"]],
            text=[f"{r:.2f}%<br>({int(f):,})" for r, f in zip(geo["fraud_rate_pct"], geo["n_frauds"])],
            textposition="outside",
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig6.add_trace(
        go.Bar(
            y=intl["country"].tolist(),
            x=intl["n_frauds"].astype(int).tolist(),
            orientation="h",
            marker_color="#f97316",
            text=[f"{int(f):,} ({r:.1f}%)" for f, r in zip(intl["n_frauds"], intl["fraud_rate_pct"])],
            textposition="outside",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig6.update_layout(**base_layout(420, {"l": 120, "r": 50, "t": 55, "b": 55}))
    fig6.update_yaxes(ticksuffix="%", row=1, col=1)
    charts["geo"] = fig_to_div(fig6, "chart_geo")

    # 7. Top 15 MCCs por Volume e por Taxa
    mv = data["mcc_vol_df"].copy()
    mv["label"] = [mcc_label(c) for c in mv["mcc"]]
    mv = mv.sort_values("n_frauds", ascending=True)

    mr = data["mcc_rate_df"].copy()
    mr["label"] = [mcc_label(c) for c in mr["mcc"]]
    mr = mr.sort_values("fraud_rate_pct", ascending=True)

    fig7 = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Top 15 MCCs por Volume de Fraudes", "Top 15 MCCs por Taxa de Fraude (≥ 5 mil tx)"),
        horizontal_spacing=0.22,
    )
    fig7.add_trace(
        go.Bar(
            y=mv["label"].tolist(),
            x=mv["n_frauds"].astype(int).tolist(),
            orientation="h",
            marker_color="#2563eb",
            text=[f"{int(f):,} ({r:.2f}%)" for f, r in zip(mv["n_frauds"], mv["fraud_rate_pct"])],
            textposition="outside",
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig7.add_trace(
        go.Bar(
            y=mr["label"].tolist(),
            x=mr["fraud_rate_pct"].astype(float).tolist(),
            orientation="h",
            marker_color="#dc2626",
            text=[f"{r:.2f}% ({int(f):,})" for r, f in zip(mr["fraud_rate_pct"], mr["n_frauds"])],
            textposition="outside",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig7.update_layout(**base_layout(540, {"l": 230, "r": 55, "t": 55, "b": 45}))
    fig7.update_xaxes(ticksuffix="%", row=1, col=2)
    charts["mcc"] = fig_to_div(fig7, "chart_mcc")

    # 8. Análise de Errors?
    es = data["err_summary_df"]
    et = data["err_types_df"].sort_values("fraud_rate_pct", ascending=True)

    fig8 = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Sem Erro vs Com Erro — Taxa de Fraude (%)", "Taxa de Fraude por Tipo de Erro Individual (%)"),
        column_widths=[0.35, 0.65],
        horizontal_spacing=0.18,
    )
    fig8.add_trace(
        go.Bar(
            x=es["err_flag"].tolist(),
            y=es["fraud_rate_pct"].tolist(),
            marker_color=["#64748b", "#dc2626"],
            text=[f"{r:.3f}%<br>({int(n):,} tx)" for r, n in zip(es["fraud_rate_pct"], es["n_tx"])],
            textposition="outside",
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig8.add_trace(
        go.Bar(
            y=et["error_type"].tolist(),
            x=et["fraud_rate_pct"].tolist(),
            orientation="h",
            marker_color="#f59e0b",
            text=[f"{r:.2f}% ({int(f):,}/{int(n):,})" for r, f, n in zip(et["fraud_rate_pct"], et["n_frauds"], et["n_tx"])],
            textposition="outside",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig8.update_layout(**base_layout(400, {"l": 60, "r": 80, "t": 55, "b": 45}))
    fig8.update_yaxes(ticksuffix="%", row=1, col=1)
    fig8.update_xaxes(ticksuffix="%", row=1, col=2)
    charts["errors"] = fig_to_div(fig8, "chart_errors")

    # 9. Perfil do Cartão (Bandeira x Tipo + Has Chip)
    cb = data["card_brand_type_df"].copy()
    cb["combo"] = cb["card_brand"] + " · " + cb["card_type"]
    cb = cb.sort_values("fraud_rate_pct", ascending=True)
    hc = data["has_chip_df"]

    fig9 = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Taxa de Fraude por Bandeira × Tipo de Cartão", "Cartão Possui Chip (Has Chip)"),
        column_widths=[0.65, 0.35],
        horizontal_spacing=0.14,
    )
    fig9.add_trace(
        go.Bar(
            y=cb["combo"].tolist(),
            x=cb["fraud_rate_pct"].tolist(),
            orientation="h",
            marker_color="#4f46e5",
            text=[f"{r:.3f}% ({int(f):,})" for r, f in zip(cb["fraud_rate_pct"], cb["n_frauds"])],
            textposition="outside",
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig9.add_trace(
        go.Bar(
            x=hc["has_chip"].tolist(),
            y=hc["fraud_rate_pct"].tolist(),
            marker_color=["#0ea5e9", "#f97316"],
            text=[f"{r:.3f}%<br>({int(n):,} tx)" for r, n in zip(hc["fraud_rate_pct"], hc["n_tx"])],
            textposition="outside",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig9.update_layout(**base_layout(400, {"l": 165, "r": 50, "t": 55, "b": 45}))
    fig9.update_xaxes(ticksuffix="%", row=1, col=1)
    fig9.update_yaxes(ticksuffix="%", row=1, col=2)
    charts["cards"] = fig_to_div(fig9, "chart_cards")

    # 10. Razão Valor/Limite + FICO + Renda
    lr = data["limit_ratio_df"]
    fc = data["fico_df"]
    inc = data["income_df"]

    fig10 = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Razão Valor / Limite do Cartão", "Faixa de FICO Score", "Renda Anual do Cliente"),
        horizontal_spacing=0.08,
    )
    fig10.add_trace(
        go.Bar(
            x=lr["bucket_label"].tolist(),
            y=lr["fraud_rate_pct"].tolist(),
            marker_color="#dc2626",
            text=[f"{r:.2f}%" for r in lr["fraud_rate_pct"]],
            textposition="outside",
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig10.add_trace(
        go.Bar(
            x=fc["bucket_label"].tolist(),
            y=fc["fraud_rate_pct"].tolist(),
            marker_color="#0284c7",
            text=[f"{r:.3f}%" for r in fc["fraud_rate_pct"]],
            textposition="outside",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig10.add_trace(
        go.Bar(
            x=inc["bucket_label"].tolist(),
            y=inc["fraud_rate_pct"].tolist(),
            marker_color="#059669",
            text=[f"{r:.3f}%" for r in inc["fraud_rate_pct"]],
            textposition="outside",
            showlegend=False,
        ),
        row=1, col=3,
    )
    fig10.update_layout(**base_layout(400, {"l": 50, "r": 30, "t": 55, "b": 70}))
    fig10.update_yaxes(ticksuffix="%")
    charts["customer_risk"] = fig_to_div(fig10, "chart_customer_risk")

    return charts


def build_recommendations(data: dict[str, Any]) -> dict[str, Any]:
    k = data["kpis"]
    base_rate = k["total_frauds"] / k["total_tx"] * 100.0

    chip = data["chip_df"].set_index("use_chip")
    online_rate = float(chip.loc["Online Transaction", "fraud_rate_pct"]) if "Online Transaction" in chip.index else 0.0
    online_share_fr = float(chip.loc["Online Transaction", "n_frauds"]) / k["total_frauds"] * 100.0 if "Online Transaction" in chip.index else 0.0

    geo = data["geo_df"].set_index("geo_segment")
    intl_rate = float(geo.loc["Internacional", "fraud_rate_pct"]) if "Internacional" in geo.index else 0.0
    intl_frauds = int(geo.loc["Internacional", "n_frauds"]) if "Internacional" in geo.index else 0
    same_state_rate = float(geo.loc["Mesmo Estado do Cliente", "fraud_rate_pct"]) if "Mesmo Estado do Cliente" in geo.index else 0.0

    vel = data["velocity_df"].set_index("vel_bucket")
    vel_15_rate = float(vel.loc["<= 15 min", "fraud_rate_pct"]) if "<= 15 min" in vel.index else 0.0
    vel_15_frauds = int(vel.loc["<= 15 min", "n_frauds"]) if "<= 15 min" in vel.index else 0

    err_sum = data["err_summary_df"].set_index("err_flag")
    err_rate = float(err_sum.loc["Com Erro", "fraud_rate_pct"]) if "Com Erro" in err_sum.index else 0.0

    top_mcc = data["mcc_rate_df"].iloc[0]
    top_mcc_str = f"{mcc_label(top_mcc['mcc'])} ({fmt_pct(top_mcc['fraud_rate_pct'], 2)})"

    lr_top = data["limit_ratio_df"].iloc[-1]
    lr_top_str = f"{lr_top['bucket_label']} ({fmt_pct(lr_top['fraud_rate_pct'], 2)})"

    ann = data["annual_df"].copy()
    full_years = ann[(ann["year"] < data["max_year"]) & (ann["n_frauds"] > 0)]
    last_full_year = int(full_years["year"].max()) if not full_years.empty else int(data["max_year"])
    first_rec_year = last_full_year - 4
    recent_stable = ann[(ann["year"] >= first_rec_year) & (ann["year"] <= last_full_year)]
    recent_tx = int(recent_stable["n_tx"].sum())
    recent_fr = int(recent_stable["n_frauds"].sum())
    recent_rate = recent_fr / recent_tx * 100.0 if recent_tx else 0.0
    tail_row = ann[ann["year"] == data["max_year"]].iloc[0]
    tail_note = ""
    if int(tail_row["n_frauds"]) == 0:
        tail_note = (
            f" Nota importante: o ano {data['max_year']} é parcial (apenas jan–fev, "
            f"{fmt_int(tail_row['n_tx'])} tx) e possui 0 fraudes rotuladas — por isso deve ser excluído do split de avaliação."
        )

    rules = [
        {
            "title": "Regra 1 · Transação Internacional / Estado Divergente",
            "signal": f"Transações internacionais apresentam taxa de fraude de {fmt_pct(intl_rate, 2)} ({fmt_int(intl_frauds)} fraudes), vs {fmt_pct(same_state_rate, 3)} no mesmo estado do cliente.",
            "proposal": "Bloquear ou exigir 2FA/step-up quando país != EUA (ou estado != residência do titular) combinado com ticket elevado ou ausência de histórico no destino.",
        },
        {
            "title": "Regra 2 · Canal Online + MCC de Alto Risco",
            "signal": f"Canal Online concentra {fmt_pct(online_share_fr, 1)} das fraudes (taxa de {fmt_pct(online_rate, 2)} vs média geral de {fmt_pct(base_rate, 3)}). MCC líder em risco: {top_mcc_str}.",
            "proposal": "Aplicar regras mais rígidas de valor e velocidade especificamente para `Online Transaction` em MCCs críticos (eletrônicos, joalherias, transferências, passagens).",
        },
        {
            "title": "Regra 3 · Velocidade por Cartão (Burst / Card Testing)",
            "signal": f"Compras repetidas no mesmo cartão em ≤ 15 minutos atingem taxa de {fmt_pct(vel_15_rate, 2)} ({fmt_int(vel_15_frauds)} fraudes).",
            "proposal": "Contar transações em janelas móveis (5 min, 15 min, 1 h, 24 h) por cartão; acionar bloqueio se contagem ou soma acumulada exceder limiar por canal.",
        },
        {
            "title": "Regra 4 · Pressão no Limite e Desvio do Perfil",
            "signal": f"Faixa de maior razão Valor/Limite ({lr_top_str}) eleva drasticamente a propensão à fraude frente a compras corriqueiras.",
            "proposal": "Comparar o valor atual contra o limite (`amount / credit_limit`) e contra a média/desvio móvel histórica do próprio usuário (`z-score` de valor).",
        },
        {
            "title": "Regra 5 · Sequência de Erros (`Errors?`)",
            "signal": f"Transações com algum erro registrado têm taxa de fraude de {fmt_pct(err_rate, 2)}.",
            "proposal": "Usar tentativas falhas anteriores (ex.: `Bad PIN`, `Bad CVV`, `Insufficient Balance`) em janela curta como gatilho de risco para a tentativa seguinte.",
        },
    ]

    leakage_alerts = [
        {
            "title": "Split estritamente temporal (Out-of-Time)",
            "detail": "Nunca usar split aleatório. Na base IBM os mesmos 2.000 clientes geram sequências ao longo de décadas; um K-Fold aleatório vaza o futuro do usuário para o treino.",
        },
        {
            "title": "Atenção à coluna `Errors?`",
            "detail": "Erros como saldo insuficiente ou CVV inválido acontecem no momento da autorização. Na produção, uma regra/modelo pré-autorização não conhece o erro que a própria transação vai gerar — mas pode usar a contagem de erros das transações anteriores do cartão.",
        },
        {
            "title": "Snapshots estáticos em `users` e `cards`",
            "detail": "`FICO Score`, `Current Age`, `Total Debt` e `Card on Dark Web` são atributos estáticos da tabela dimensional (sem histórico temporal). Ao cruzar com transações antigas (ex.: 2002), representam foto posterior. Use janela recente e avalie se `card_on_dark_web` é constante/informativa.",
        },
        {
            "title": "Estornos (`amount < 0`)",
            "detail": f"Existem {fmt_int(k['neg_count'])} registros com valor negativo ({fmt_int(k['neg_fraud_count'])} marcados como fraude). É obrigatório definir na política de negócio se estornos entram na pontuação de risco ou são filtrados antes do scoring.",
        },
    ]

    window_rec = {
        "suggested_window": f"{first_rec_year} a {last_full_year} (últimos 5 anos completos com fraudes)",
        "train_period": f"{first_rec_year}–{last_full_year - 2} (Treino de modelos e calibração das regras)",
        "val_period": f"{last_full_year - 1} (Validação temporal e ajuste de thresholds / FP)",
        "test_period": f"{last_full_year} (Teste cego Out-of-Time: Regras Duras vs ML vs Híbrido)",
        "stats": f"Esse recorte recente soma {fmt_int(recent_tx)} transações e {fmt_int(recent_fr)} fraudes (taxa média de {fmt_pct(recent_rate, 3)}), mantendo volume estatístico robusto, menor distorção de hardware antigo e alinhamento com a foto cadastral.{tail_note}",
    }

    return {"rules": rules, "leakage_alerts": leakage_alerts, "window_rec": window_rec}


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>EDA Inicial · Prevenção a Fraudes (Base IBM)</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      --bg: #f1f5f9;
      --surface: #ffffff;
      --slate-900: #0f172a;
      --slate-800: #1e293b;
      --slate-600: #475569;
      --slate-400: #94a3b8;
      --border: #e2e8f0;
      --blue: #2563eb;
      --red: #dc2626;
      --amber: #d97706;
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
      padding: 28px 32px 20px;
      border-bottom: 3px solid var(--blue);
    }
    .header-inner {
      max-width: 1380px;
      margin: 0 auto;
    }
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
    h1 {
      margin: 0 0 6px;
      font-size: 26px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .subtitle {
      margin: 0;
      color: #cbd5e1;
      font-size: 14px;
    }
    nav {
      position: sticky;
      top: 0;
      z-index: 50;
      background: rgba(255, 255, 255, 0.95);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
      padding: 10px 32px;
    }
    .nav-inner {
      max-width: 1380px;
      margin: 0 auto;
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }
    .nav-link {
      text-decoration: none;
      color: var(--slate-600);
      font-size: 13px;
      font-weight: 600;
      padding: 6px 12px;
      border-radius: 8px;
      transition: all 0.15s ease;
    }
    .nav-link:hover {
      background: #eff6ff;
      color: var(--blue);
    }
    main {
      max-width: 1380px;
      margin: 24px auto 48px;
      padding: 0 24px;
    }
    section {
      margin-bottom: 36px;
      scroll-margin-top: 64px;
    }
    .section-header {
      margin-bottom: 14px;
    }
    .section-header h2 {
      margin: 0 0 4px;
      font-size: 20px;
      color: var(--slate-900);
    }
    .section-header p {
      margin: 0;
      color: var(--slate-600);
      font-size: 14px;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin-bottom: 24px;
    }
    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-card.accent-red { border-top: 3px solid var(--red); }
    .kpi-card.accent-blue { border-top: 3px solid var(--blue); }
    .kpi-card.accent-amber { border-top: 3px solid var(--amber); }
    .kpi-card.accent-green { border-top: 3px solid var(--emerald); }
    .kpi-label {
      font-size: 12px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--slate-600);
      margin-bottom: 6px;
    }
    .kpi-value {
      font-size: 22px;
      font-weight: 700;
      color: var(--slate-900);
      margin-bottom: 4px;
    }
    .kpi-sub {
      font-size: 12px;
      color: var(--slate-600);
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
      margin-bottom: 18px;
    }
    .grid-2 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 18px;
    }
    .grid-3 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 16px;
    }
    .diag-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }
    .diag-box {
      background: #f8fafc;
      border: 1px solid var(--border);
      border-left: 4px solid var(--blue);
      border-radius: 10px;
      padding: 14px 16px;
    }
    .diag-box.warn { border-left-color: var(--amber); }
    .diag-box.ok { border-left-color: var(--emerald); }
    .diag-box h4 { margin: 0 0 6px; font-size: 14px; color: var(--slate-900); }
    .diag-box p { margin: 0; font-size: 13px; color: var(--slate-600); }
    .tab-buttons {
      display: flex;
      gap: 8px;
      margin-bottom: 12px;
      flex-wrap: wrap;
    }
    .tab-btn {
      border: 1px solid var(--border);
      background: #f8fafc;
      color: var(--slate-600);
      font-weight: 600;
      font-size: 13px;
      padding: 7px 14px;
      border-radius: 8px;
      cursor: pointer;
    }
    .tab-btn.active {
      background: var(--slate-900);
      color: #ffffff;
      border-color: var(--slate-900);
    }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    th, td {
      padding: 9px 12px;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }
    th {
      background: #f8fafc;
      color: var(--slate-600);
      font-weight: 600;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }
    tr:hover td { background: #f8fafc; }
    code {
      background: #f1f5f9;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 12px;
      color: #0f172a;
    }
    .pill {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
    }
    .pill-ok { background: #dcfce7; color: #166534; }
    .pill-warn { background: #fef3c7; color: #92400e; }
    .rule-item {
      border: 1px solid var(--border);
      border-left: 4px solid var(--blue);
      border-radius: 10px;
      padding: 14px 16px;
      background: #ffffff;
    }
    .rule-item h4 { margin: 0 0 6px; font-size: 15px; color: var(--slate-900); }
    .rule-item p { margin: 4px 0; font-size: 13px; color: var(--slate-600); }
    .leak-item {
      border: 1px solid #fecaca;
      border-left: 4px solid var(--red);
      border-radius: 10px;
      padding: 14px 16px;
      background: #fffafa;
    }
    .leak-item h4 { margin: 0 0 6px; font-size: 14px; color: #991b1b; }
    .leak-item p { margin: 0; font-size: 13px; color: #7f1d1d; }
    .window-box {
      background: linear-gradient(135deg, #eff6ff 0%, #f8fafc 100%);
      border: 1px solid #bfdbfe;
      border-radius: 12px;
      padding: 18px 20px;
    }
    .window-box h3 { margin: 0 0 10px; font-size: 17px; color: #1e3a8a; }
    .window-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 12px;
      margin: 12px 0;
    }
    .window-step {
      background: #ffffff;
      border: 1px solid #dbeafe;
      border-radius: 8px;
      padding: 12px;
      font-size: 13px;
    }
    footer {
      text-align: center;
      color: var(--slate-400);
      font-size: 12px;
      padding: 20px;
    }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div class="badge">FASE 1 · EXPLORAÇÃO DA BASE TRANSACIONAL</div>
      <h1>Antifraude IBM Credit Card Transactions — Visão Inicial</h1>
      <p class="subtitle">Raio-X estrutural, dinâmica temporal e mapeamento de sinais para desenho de Regras Duras vs Modelos de ML</p>
    </div>
  </header>

  <nav>
    <div class="nav-inner">
      <a class="nav-link" href="#kpis">Resumo Executivo</a>
      <a class="nav-link" href="#qualidade">1. Estrutura & Qualidade</a>
      <a class="nav-link" href="#temporal">2. Dinâmica Temporal</a>
      <a class="nav-link" href="#sinais">3. Onde Mora a Fraude</a>
      <a class="nav-link" href="#perfil">4. Clientes & Cartões</a>
      <a class="nav-link" href="#estrategia">5. Diagnóstico Regras vs ML</a>
    </div>
  </nav>

  <main>
    <section id="kpis">
      <div class="kpi-grid">
        <div class="kpi-card accent-blue">
          <div class="kpi-label">Total de Transações</div>
          <div class="kpi-value">{{ kpi.total_tx }}</div>
          <div class="kpi-sub">{{ kpi.active_users }} clientes · {{ kpi.active_cards }} cartões</div>
        </div>
        <div class="kpi-card accent-red">
          <div class="kpi-label">Fraudes Confirmadas</div>
          <div class="kpi-value">{{ kpi.total_frauds }}</div>
          <div class="kpi-sub">Taxa: {{ kpi.fraud_rate_pct }} ({{ kpi.fraud_rate_bps }})</div>
        </div>
        <div class="kpi-card accent-green">
          <div class="kpi-label">Volume Financeiro (Compras)</div>
          <div class="kpi-value">{{ kpi.pos_volume_compact }}</div>
          <div class="kpi-sub">Estornos separados: {{ kpi.neg_volume_compact }}</div>
        </div>
        <div class="kpi-card accent-red">
          <div class="kpi-label">Exposição Financeira (Fraudes)</div>
          <div class="kpi-value">{{ kpi.pos_fraud_vol_compact }}</div>
          <div class="kpi-sub">{{ kpi.fraud_vol_pct }} do volume positivo ({{ kpi.fraud_vol_bps }})</div>
        </div>
        <div class="kpi-card accent-amber">
          <div class="kpi-label">Ticket Médio (Compras &gt; 0)</div>
          <div class="kpi-value">{{ kpi.avg_fraud_pos }} <span style="font-size:13px;font-weight:500;color:#64748b">fraude</span></div>
          <div class="kpi-sub">Legítima: {{ kpi.avg_legit_pos }} · Mediana: {{ kpi.med_fraud_pos }} vs {{ kpi.med_legit_pos }}</div>
        </div>
        <div class="kpi-card accent-blue">
          <div class="kpi-label">Janela Completa da Base</div>
          <div class="kpi-value" style="font-size:18px;">{{ kpi.period_span }}</div>
          <div class="kpi-sub">Timestamps contínuos minuto a minuto</div>
        </div>
      </div>
    </section>

    <section id="qualidade">
      <div class="section-header">
        <h2>1. Raio-X Estrutural & Qualidade dos Dados</h2>
        <p>Integridade relacional entre transações, cartões e clientes, nulos estruturais e comportamento de estornos.</p>
      </div>

      <div class="diag-grid">
        <div class="diag-box ok">
          <h4>Integridade de Joins (100%)</h4>
          <p>Cobertura <code>transactions → users</code>: <strong>{{ kpi.join_users_pct }}</strong>. Cobertura <code>transactions → cards</code>: <strong>{{ kpi.join_cards_pct }}</strong> sobre {{ kpi.join_total }} registros.</p>
        </div>
        <div class="diag-box warn">
          <h4>Estornos / Valores Negativos (amount &lt; 0)</h4>
          <p>Há <strong>{{ kpi.neg_count }}</strong> registros negativos (total {{ kpi.neg_volume_compact }}), sendo <strong>{{ kpi.neg_fraud_count }}</strong> marcados como fraude ({{ kpi.neg_fraud_vol_compact }}). Devem ser tratados à parte no pipeline.</p>
        </div>
        <div class="diag-box">
          <h4>Nulos Estruturais em Compras Online</h4>
          <p>Das <strong>{{ kpi.online_city_count }}</strong> transações com <code>merchant_city = 'ONLINE'</code>, <strong>{{ kpi.online_null_state_pct }}</strong> não possuem estado e <strong>{{ kpi.online_null_zip_pct }}</strong> não possuem CEP — comportamento esperado de e-commerce.</p>
        </div>
        <div class="diag-box">
          <h4>Cartão na Dark Web (<code>card_on_dark_web</code>)</h4>
          <p>{% for row in dark_web_rows %}<strong>{{ row.label }}</strong>: {{ row.cards }} cartões / {{ row.tx }} tx ({{ row.rate }} fraude){% if not loop.last %} · {% endif %}{% endfor %}</p>
        </div>
      </div>

      <div class="card">
        <div class="tab-buttons">
          <button class="tab-btn active" onclick="showTab('tab-tx', this)">transactions.parquet (17 colunas)</button>
          <button class="tab-btn" onclick="showTab('tab-cards', this)">cards.parquet (11 colunas)</button>
          <button class="tab-btn" onclick="showTab('tab-users', this)">users.parquet (17 colunas)</button>
        </div>

        <div id="tab-tx" class="tab-panel active">
          <table>
            <thead><tr><th>Coluna</th><th>Tipo</th><th>Nulos</th><th>% Nulos</th><th>Cardinalidade (aprox.)</th></tr></thead>
            <tbody>
              {% for r in schema_tx %}
              <tr>
                <td><code>{{ r.column }}</code></td>
                <td>{{ r.dtype }}</td>
                <td>{{ r.null_count }}</td>
                <td><span class="pill {{ 'pill-warn' if r.null_pct_num > 0 else 'pill-ok' }}">{{ r.null_pct }}</span></td>
                <td>{{ r.cardinality }}</td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>

        <div id="tab-cards" class="tab-panel">
          <table>
            <thead><tr><th>Coluna</th><th>Tipo</th><th>Nulos</th><th>% Nulos</th><th>Cardinalidade</th></tr></thead>
            <tbody>
              {% for r in schema_cards %}
              <tr>
                <td><code>{{ r.column }}</code></td>
                <td>{{ r.dtype }}</td>
                <td>{{ r.null_count }}</td>
                <td><span class="pill {{ 'pill-warn' if r.null_pct_num > 0 else 'pill-ok' }}">{{ r.null_pct }}</span></td>
                <td>{{ r.cardinality }}</td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>

        <div id="tab-users" class="tab-panel">
          <table>
            <thead><tr><th>Coluna</th><th>Tipo</th><th>Nulos</th><th>% Nulos</th><th>Cardinalidade</th></tr></thead>
            <tbody>
              {% for r in schema_users %}
              <tr>
                <td><code>{{ r.column }}</code></td>
                <td>{{ r.dtype }}</td>
                <td>{{ r.null_count }}</td>
                <td><span class="pill {{ 'pill-warn' if r.null_pct_num > 0 else 'pill-ok' }}">{{ r.null_pct }}</span></td>
                <td>{{ r.cardinality }}</td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="temporal">
      <div class="section-header">
        <h2>2. Dinâmica Temporal & Escolha da Janela</h2>
        <p>Evolução histórica para decidir o recorte temporal de trabalho e a separação Out-of-Time.</p>
      </div>
      <div class="card">{{ charts.annual | safe }}</div>
      <div class="card">{{ charts.monthly | safe }}</div>
    </section>

    <section id="sinais">
      <div class="section-header">
        <h2>3. Onde Mora a Fraude (Insumo Direto para Regras Duras)</h2>
        <p>Distribuição de risco por canal, ticket, horário, geografia, código MCC e ocorrências de erro.</p>
      </div>
      <div class="card">{{ charts.channel | safe }}</div>
      <div class="card">{{ charts.amount | safe }}</div>
      <div class="card">{{ charts.heatmap | safe }}</div>
      <div class="card">{{ charts.geo | safe }}</div>
      <div class="card">{{ charts.mcc | safe }}</div>
      <div class="card">{{ charts.errors | safe }}</div>
    </section>

    <section id="perfil">
      <div class="section-header">
        <h2>4. Perfil de Clientes e Cartões</h2>
        <p>Como características do plástico (bandeira, tipo, chip, limite) e do portador (FICO, renda) interagem com a fraude.</p>
      </div>
      <div class="card">{{ charts.cards | safe }}</div>
      <div class="card">{{ charts.customer_risk | safe }}</div>
    </section>

    <section id="estrategia">
      <div class="section-header">
        <h2>5. Diagnóstico Estratégico: Regras Duras vs Modelos de ML</h2>
        <p>Hipóteses iniciais fundamentadas nos dados, cuidados contra data leakage e proposta concreta de recorte.</p>
      </div>

      <h3 style="margin: 12px 0 10px; font-size: 16px;">Hipóteses de Regras Duras (Baseline Heurístico)</h3>
      <div class="grid-2" style="margin-bottom: 20px;">
        {% for rule in rec.rules %}
        <div class="rule-item">
          <h4>{{ rule.title }}</h4>
          <p><strong>Sinal observado:</strong> {{ rule.signal }}</p>
          <p><strong>Proposta de regra:</strong> {{ rule.proposal }}</p>
        </div>
        {% endfor %}
      </div>

      <h3 style="margin: 12px 0 10px; font-size: 16px;">Alertas Críticos de Modelagem & Data Leakage</h3>
      <div class="grid-2" style="margin-bottom: 20px;">
        {% for alert in rec.leakage_alerts %}
        <div class="leak-item">
          <h4>{{ alert.title }}</h4>
          <p>{{ alert.detail }}</p>
        </div>
        {% endfor %}
      </div>

      <div class="window-box">
        <h3>Recomendação Concreta de Janela Temporal ({{ rec.window_rec.suggested_window }})</h3>
        <p style="margin:0 0 10px; font-size:14px; color:#1e293b;">{{ rec.window_rec.stats }}</p>
        <div class="window-grid">
          <div class="window-step"><strong>Treino:</strong><br/>{{ rec.window_rec.train_period }}</div>
          <div class="window-step"><strong>Validação / Calibração:</strong><br/>{{ rec.window_rec.val_period }}</div>
          <div class="window-step"><strong>Teste Cego (Out-of-Time):</strong><br/>{{ rec.window_rec.test_period }}</div>
        </div>
      </div>
    </section>
  </main>

  <footer>
    Gerado com DuckDB + Plotly · Projeto Prevenção a Fraudes (Base Sintética IBM Credit Card Transactions)
  </footer>

  <script>
    function showTab(panelId, btn) {
      document.querySelectorAll('.tab-panel').forEach(el => el.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
      document.getElementById(panelId).classList.add('active');
      btn.classList.add('active');
    }
  </script>
</body>
</html>
"""


def render_report(data: dict[str, Any], charts: dict[str, str], rec: dict[str, Any], out_path: Path) -> None:
    k = data["kpis"]
    fraud_rate = k["total_frauds"] / k["total_tx"] * 100.0
    fraud_vol_pct = k["pos_fraud_volume"] / k["pos_volume"] * 100.0 if k["pos_volume"] else 0.0

    kpi_view = {
        "total_tx": fmt_int(k["total_tx"]),
        "total_frauds": fmt_int(k["total_frauds"]),
        "fraud_rate_pct": fmt_pct(fraud_rate, 3),
        "fraud_rate_bps": fmt_bps(fraud_rate * 100.0),
        "pos_volume_compact": fmt_money_compact(k["pos_volume"]),
        "neg_volume_compact": fmt_money_compact(k["neg_volume"]),
        "pos_fraud_vol_compact": fmt_money_compact(k["pos_fraud_volume"]),
        "neg_fraud_vol_compact": fmt_money_compact(k["neg_fraud_volume"]),
        "fraud_vol_pct": fmt_pct(fraud_vol_pct, 3),
        "fraud_vol_bps": fmt_bps(fraud_vol_pct * 100.0),
        "avg_legit_pos": fmt_money(k["avg_legit_pos"]),
        "avg_fraud_pos": fmt_money(k["avg_fraud_pos"]),
        "med_legit_pos": fmt_money(k["med_legit_pos"]),
        "med_fraud_pos": fmt_money(k["med_fraud_pos"]),
        "period_span": f"{str(k['min_ts'])[:10]} a {str(k['max_ts'])[:10]}",
        "active_users": fmt_int(k["active_users"]),
        "active_cards": fmt_int(k["active_cards"]),
        "join_total": fmt_int(k["join_total"]),
        "join_users_pct": fmt_pct(k["join_users_pct"], 2),
        "join_cards_pct": fmt_pct(k["join_cards_pct"], 2),
        "neg_count": fmt_int(k["neg_count"]),
        "neg_fraud_count": fmt_int(k["neg_fraud_count"]),
        "online_city_count": fmt_int(k["online_city_count"]),
        "online_null_state_pct": fmt_pct(k["online_null_state"] / max(k["online_city_count"], 1) * 100.0, 2),
        "online_null_zip_pct": fmt_pct(k["online_null_zip"] / max(k["online_city_count"], 1) * 100.0, 2),
    }

    dark_web_rows = []
    for _, row in data["dark_web_df"].iterrows():
        n_tx = int(row["n_tx"])
        n_fr = int(row["n_frauds"])
        rate = (n_fr / n_tx * 100.0) if n_tx else 0.0
        dark_web_rows.append(
            {
                "label": row["card_on_dark_web"],
                "cards": fmt_int(row["n_cards"]),
                "tx": fmt_int(n_tx),
                "rate": fmt_pct(rate, 3),
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    html = Template(HTML_TEMPLATE).render(
        kpi=kpi_view,
        dark_web_rows=dark_web_rows,
        schema_tx=data["schema_tx"],
        schema_cards=data["schema_cards"],
        schema_users=data["schema_users"],
        charts=charts,
        rec=rec,
    )
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    con = duckdb.connect()
    try:
        data = collect_analytics(con)
    finally:
        con.close()

    charts = build_charts(data)
    rec = build_recommendations(data)
    render_report(data, charts, rec, OUT_HTML)

    k = data["kpis"]
    fraud_rate = k["total_frauds"] / k["total_tx"] * 100.0
    print(f"[ok] Relatório gerado em {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB) em {time.perf_counter() - t0:.1f}s")
    print("=== Resumo de Métricas Chave ===")
    print(f"Transações: {k['total_tx']:,} | Fraudes: {k['total_frauds']:,} ({fraud_rate:.4f}%)")
    print(f"Período   : {k['min_ts']} -> {k['max_ts']}")
    print(f"Volume +  : US$ {k['pos_volume']:,.2f} | Volume Fraude +: US$ {k['pos_fraud_volume']:,.2f}")
    print(f"Estornos  : {k['neg_count']:,} registros (US$ {k['neg_volume']:,.2f}) | Fraudes em estornos: {k['neg_fraud_count']:,}")
    print(f"Ticket Med: Legítima US$ {k['avg_legit_pos']:.2f} (mediana {k['med_legit_pos']:.2f}) vs Fraude US$ {k['avg_fraud_pos']:.2f} (mediana {k['med_fraud_pos']:.2f})")
    print("Canal:\n" + data["chip_df"].to_string(index=False))
    print("Geografia:\n" + data["geo_df"].to_string(index=False))
    print("Erros (resumo):\n" + data["err_summary_df"].to_string(index=False))
    print("Velocidade:\n" + data["velocity_df"].to_string(index=False))


if __name__ == "__main__":
    main()
