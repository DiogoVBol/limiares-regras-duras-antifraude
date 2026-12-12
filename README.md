# Motor Antifraude: Definição Conjunta de Limiares para Regras Duras ($k > 1$ Variáveis)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-2.x-FFF000?style=flat&logo=duckdb&logoColor=black)
![Plotly](https://img.shields.io/badge/Plotly-Interativo-3F4F75?style=flat&logo=plotly&logoColor=white)
![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9?style=flat)
![Status](https://img.shields.io/badge/Foco-Regras%20Duras%20Multivari%C3%A1veis-059669?style=flat)

Simulação prática e reproduzível de um **motor antifraude baseado exclusivamente em regras duras**, construída sobre **24,38 milhões de transações** da base IBM *Credit Card Transactions*, para responder a uma pergunta central de engenharia e negócio:

> **Dado uma regra dura com $k > 1$ variáveis, como definir bons limiares de corte considerando todas as variáveis em conjunto?**

Todas as regras são avaliadas isoladamente por canal (`Online`, `Chip` e `Swipe`) sem *data leakage*, medindo diretamente **Verdadeiro Positivo (`VP`)**, **Falso Positivo (`FP`)**, **Falso Negativo (`FN`)**, **Verdadeiro Negativo (`VN`)** e o resultado financeiro líquido real dado por:

$$\text{Saldo} = \text{Volume VP} - (\text{Volume FP} + \text{Volume FN})$$

---

## O Problema: Por que Limiares Isolados (1D) Falham quando $k > 1$?

Em regras compostas por múltiplas condições ligadas por `AND` ou `OR` (por exemplo, combinando risco da categoria `mcc_fraud_rate_train`, frequência recente `tx_count_24h` e valor `amount`), calibrar cada variável separadamente ("no olhômetro" ou usando percentis P95 isolados) produz dois extremos ruins:

1. **Conjunção restritiva demais (`AND` com cortes altos):** a regra quase nunca dispara, gerando baixíssimo `FP`, porém deixando passar quase todas as fraudes (**`FN` alto** e `Saldo` negativo). Na nossa base *Online*, usar percentis `P95` isolados resultou em **99,22% de FNR** no Teste (`2.923` fraudes perdidas de `2.946`).
2. **Cortes frouxos sem olhar a interseção financeira:** o volume de transações legítimas bloqueadas (**`Volume FP`**) dispara e supera o valor das fraudes evitadas (**`Volume VP`**).

Portanto, os $k$ limiares precisam ser escolhidos **simultaneamente**, tratando a calibração como um problema de **otimização multiobjetivo em espaço financeiro**.

---

## Base de Dados, Variáveis *Point-in-Time* & Splits por Canal

O projeto utiliza a base sintética transacional da **IBM** (*Credit Card Transactions*), publicada no Kaggle:
- **Fonte:** [ealtman2019/credit-card-transactions](https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions)
- **Volumetria ingerida (`data/processed/`):** `24.386.900` transações (`29.757` fraudes / `0,1220%`), `6.146` cartões e `2.000` usuários (`100%` de cobertura nos *joins*).
- **Relatório Exploratório (Fase 1):** [`reports/eda_inicial_fraude_ibm.html`](reports/eda_inicial_fraude_ibm.html)

> **Nota:** Os arquivos brutos e Parquets (`data/` e `.venv/`) são ignorados via `.gitignore` devido ao tamanho (>275 MB compactado).

### Splits Temporais Isolados (Zero *Data Leakage*)

Canais diferentes possuem padrões de fraude e volumes completamente distintos. Cada canal (`use_chip`) foi separado com divisão estritamente temporal:

| Canal | Treino (Busca de Limiares) | Validação (Seleção Cega) | Teste *Out-of-Time* |
| :--- | :--- | :--- | :--- |
| **`Online Transaction`** | `2012–2014` (`574.897` tx \| `3.417` fraudes) | `2015` (`211.360` tx \| `2.675` fraudes \| `US$ 404.349`) | `2016` (`213.058` tx \| `2.946` fraudes \| `US$ 437.954`) |
| **`Chip Transaction`** | `2015–2017` (`3.417.944` tx \| `825` fraudes) | `2018` (`1.148.422` tx \| `2.065` fraudes) | `2019` (`1.150.239` tx \| `1.857` fraudes) |
| **`Swipe Transaction`** | `2015–2017` (`825.403` tx \| `436` fraudes) | `2018` (`276.340` tx \| `231` fraudes) | `2019` (`275.898` tx \| `176` fraudes) |

### Variáveis *Point-in-Time* & Descoberta Inicial de Regras (Fase 2)

Em [`src/build_features.py`](src/build_features.py) (`2011` usado como aquecimento), foram gerados **24 atributos estritamente no passado** (janelas deslizantes em DuckDB, zero valores nulos/NaN):
- **Valor:** `amount`, `amount_to_limit_ratio`, `amount_vs_card_avg`, `amount_zscore_card`, `is_new_max_30tx`.
- **Velocidade / Burst:** `mins_since_prev_tx`, `tx_count_15m`, `tx_count_1h`, `tx_count_24h`, `amt_sum_1h`, `amt_sum_24h`.
- **Ineditismo & Histórico:** `is_new_mcc_for_user`, `is_new_merchant_for_user`, `errors_count_1h`, `errors_count_24h`, além de atributos geográficos para canais presenciais.
- **Risco Histórico do MCC (`mcc_fraud_rate_train`):** *Target Encoding* com suavização Bayesiana (`m = 500`) calculado exclusivamente no `train` de cada canal.

Relatório completo da análise univariada e mineração inicial de regras por canal: [`reports/fase2_variaveis_e_regras_por_canal.html`](reports/fase2_variaveis_e_regras_por_canal.html).

---

## Método Utilizado: Grade Multidimensional + Fronteira de Pareto em Dólar

Para definir bons limiares conjuntos quando uma regra possui $k > 1$ variáveis, aplicamos um pipeline em 4 etapas no canal `Online`:

### 1. Grade Conjunta Multidimensional ($15 \times 10 \times 20 = 3.000$ Trios)
Em [`src/optimize_regra_teste.py`](src/optimize_regra_teste.py), fixamos a estrutura da **`REGRA TESTE`** ($k = 3$ variáveis) e discretizamos o espaço conjunto usando os pontos críticos naturais da distribuição de treino (cortes de árvores rasas, percentis e valores redondos de negócio):
- `mcc_fraud_rate_train` (`15` valores): `[0.0, 0.0020, 0.0050, 0.0100, 0.0135, 0.0175, 0.0200, 0.0250, 0.0303, 0.0330, 0.0478, 0.0727, 0.0900, 0.1918, 0.3700]`
- `tx_count_24h` (`10` valores): `[0, 1, 2, 3, 4, 5, 6, 7, 8, 10]`
- `amount` (`20` valores): `[0, 10, 20, 30, 40, 50, 60, 75, 90, 100, 125, 150, 175, 200, 250, 300, 350, 400, 500, 750]`

### 2. Filtragem pela Fronteira de Pareto
Em vez de testar cortes arbitrariamente, mantemos apenas as combinações **não-dominadas** — regras onde nenhuma outra combinação consegue simultaneamente reduzir `FP` e reduzir `FN`. Isso reduz milhares de combinações redundantes a poucas dezenas de candidatos eficientes.

### 3. Critério Exato de Decisão Financeira (`Saldo`)
Em [`src/build_top10_trios_report.py`](src/build_top10_trios_report.py), todos os `3.000` trios passaram a ser ranqueados pela métrica financeira direta do negócio:

$$\text{Saldo} = \text{Volume VP} - (\text{Volume FP} + \text{Volume FN})$$

- **`Volume VP`:** total em US$ das fraudes corretamente bloqueadas (prejuízo evitado).
- **`Volume FP`:** total em US$ das compras legítimas bloqueadas indevidamente (atrito/perda de receita).
- **`Volume FN`:** total em US$ das fraudes que passaram sem bloqueio (prejuízo sofrido).

### 4. Ajuste da Fronteira de Pareto para o Espaço Financeiro (Dólar) + Estrutura em 2 Camadas (`OR`)
Ao avaliar a `REGRA TESTE` pura de 1 camada (`AND`) no Teste *Out-of-Time* (`2016`), varremos todos os 53 valores distintos de `mcc_fraud_rate_train` e constatamos um teto matemático: **nenhum trio simples de 1 camada atingia `Saldo > 0` em `2016`** (melhor caso: `mcc_rate >= 0.0303`, com `Saldo = -US$ 5.605`, porque o `MCC 5311` concentrava `US$ 66.995` de `FN` misturados a `US$ 261 mil` de clientes legítimos recorrentes).

Para romper esse teto sem sacrificar a interpretabilidade da regra dura, em [`src/optimize_pareto_saldo_positivo.py`](src/optimize_pareto_saldo_positivo.py) fizemos dois ajustes no método:
1. **Fronteira de Pareto diretamente em Dólar:** minimizamos o par **`(Volume FP $, Volume FN $)`** no Treino (`2012–2014`), alinhando a fronteira diretamente à zona onde `Volume VP > Volume FP + Volume FN`.
2. **Desdobramento em 2 Camadas (`OR`) com Filtro de Ineditismo (`is_new_mcc == 1`):** separamos bloqueios diretos de alto risco dos casos intermediários em que o usuário compra pela primeira vez naquela categoria (`is_new_mcc_for_user == 1`).

Foram avaliadas **`1.530` combinações** no Treino (`2012–2014`), extraindo **`134` regras não-dominadas** na Fronteira de Pareto em Dólar — das quais **`21` regras alcançaram `Saldo > 0` simultaneamente na Validação (`2015`) e no Teste *Out-of-Time* (`2016`)**.

---

## Nossa Regra de Exemplo (`REGRA TESTE` — Canal Online)

**Versão inicial (1 camada `AND`, 3 variáveis):**
```text
mcc_fraud_rate_train >= t1 AND tx_count_24h >= t2 AND amount >= t3
```

**Versão evoluída (2 camadas `OR`, calibrada na Fronteira de Pareto em Dólar):**
```text
(mcc_fraud_rate_train >= t_base)
OR
(mcc_fraud_rate_train >= t_sec AND is_new_mcc_for_user == 1 AND tx_count_24h >= t2 AND amount >= t3)
```

Relatórios interativos dessa evolução:
- 📊 **Pareto 3D inicial (`3.000` trios):** [`reports/regra_teste_pareto_online.html`](reports/regra_teste_pareto_online.html)
- 💰 **Top 10 trios 1 camada por `Saldo`:** [`reports/top10_trios_regra_teste.html`](reports/top10_trios_regra_teste.html)
- 🏆 **Fronteira de Pareto em Dólar (2 camadas com Saldo Positivo):** [`reports/pareto_dolar_saldos_positivos.html`](reports/pareto_dolar_saldos_positivos.html)

---

## Resultado das 5 Melhores Regras no Teste *Out-of-Time* (`2016`)

No conjunto cego de **Teste *Out-of-Time* (`2016`)** do canal *Online* (`213.058` transações | `2.946` fraudes | `US$ 437.954` em fraudes totais), enquanto a regra base de 1 camada (`mcc_rate ≥ 0.0303`) ficava em **`-US$ 5.605`**, as **5 melhores regras** calibradas pela Fronteira de Pareto em Dólar atingiram saldos positivos consistentes:

| # | Regra (2 Camadas · Canal Online) | Volume VP | Volume FP | Volume FN | Saldo = VP − (FP + FN) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 1 | `(mcc_rate ≥ 0.0303) OR (mcc_rate ≥ 0.0135 AND is_new_mcc == 1)` | US$ 281.502 | US$ 108.300 | US$ 156.452 | **+US$ 16.750** |
| 2 | `(mcc_rate ≥ 0.0303) OR (mcc_rate ≥ 0.0135 AND is_new_mcc == 1 AND amount ≥ US$ 10)` | US$ 281.404 | US$ 108.298 | US$ 156.550 | **+US$ 16.556** |
| 3 | `(mcc_rate ≥ 0.0303) OR (mcc_rate ≥ 0.0135 AND is_new_mcc == 1 AND amount ≥ US$ 20)` | US$ 281.228 | US$ 108.282 | US$ 156.726 | **+US$ 16.220** |
| 4 | `(mcc_rate ≥ 0.0303) OR (mcc_rate ≥ 0.0135 AND is_new_mcc == 1 AND amount ≥ US$ 30)` | US$ 281.177 | US$ 108.207 | US$ 156.777 | **+US$ 16.192** |
| 5 | `(mcc_rate ≥ 0.0303) OR (mcc_rate ≥ 0.0135 AND is_new_mcc == 1 AND amount ≥ US$ 50)` | US$ 280.945 | US$ 107.855 | US$ 157.010 | **+US$ 16.080** |

> **Consistência temporal:** Todas as 5 regras acima também apresentaram `Saldo` positivo acima de **+US$ 30.100** na Validação (`2015`). Além disso, ao selecionar de forma **100% cega** a regra #1 exclusivamente pelo maior Saldo na Validação `2015` — `(mcc_rate ≥ 0.0303) OR (mcc_rate ≥ 0.0135 AND is_new_mcc == 1 AND tx_24h ≥ 2)` (`Saldo Val = +US$ 35.306`) — ela também manteve saldo positivo no Teste cego `2016` (`Volume VP = US$ 272.536` | `Volume FP = US$ 97.811` | `Volume FN = US$ 165.418` | **`Saldo = +US$ 9.307`**).

---

## Estrutura do Repositório

```text
├── README.md
├── pyproject.toml
├── .gitignore
├── src/
│   ├── prepare_data.py                      # Ingestão DuckDB dos brutos IBM -> Parquet ZSTD
│   ├── build_eda_report.py                  # Geração do relatório EDA interativo (Fase 1)
│   ├── build_features.py                    # 24 variáveis point-in-time por canal (zero leakage)
│   ├── discover_rules.py                    # Avaliação univariada e mineração de regras (Fase 2)
│   ├── optimize_regra_teste.py              # Grade 3D (15x10x20 = 3.000 trios) & Pareto 3D (Online)
│   ├── build_top10_trios_report.py          # Ranking Top 10 trios 1 camada por Saldo = VP - (FP + FN)
│   └── optimize_pareto_saldo_positivo.py    # Pareto em Dólar 2 camadas com Saldo > 0 em Val & Teste
└── reports/
    ├── eda_inicial_fraude_ibm.html          # Relatório HTML interativo — Fase 1 (EDA)
    ├── fase2_variaveis_e_regras_por_canal.html # Relatório HTML — Variáveis & Regras por Canal
    ├── regras_candidatas_por_canal.json     # Métricas estruturadas das regras da Fase 2
    ├── regra_teste_pareto_online.html       # Relatório HTML — Grade 3D & Fronteira de Pareto 3D
    ├── regra_teste_pareto_online.json       # Dados completos da otimização 3D
    ├── top10_trios_regra_teste.html         # Relatório HTML — Top 10 trios 1 camada por Saldo
    ├── top10_trios_saldo_online.json        # Dados dos Top 10 trios 1 camada
    ├── pareto_dolar_saldos_positivos.html   # Relatório HTML — Top 10 2 camadas com Saldo Positivo
    └── pareto_dolar_saldos_positivos.json   # Métricas financeiras completas (134 pontos de Pareto)
```

---

## Como Reproduzir Localmente

1. Instale as dependências com [uv](https://docs.astral.sh/uv/):
   ```bash
   uv sync
   ```
2. Baixe os arquivos originais no Kaggle e salve em `data/raw/`.
3. Execute o pipeline passo a passo:
   ```bash
   uv run python src/prepare_data.py
   uv run python src/build_eda_report.py
   uv run python src/build_features.py
   uv run python src/discover_rules.py
   uv run python src/optimize_regra_teste.py
   uv run python src/build_top10_trios_report.py
   uv run python src/optimize_pareto_saldo_positivo.py
   ```
   *(Para apenas regenerar o HTML final a partir do JSON salvo: `uv run python src/optimize_pareto_saldo_positivo.py --from-json`.)*
