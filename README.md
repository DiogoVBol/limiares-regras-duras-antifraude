# Motor Antifraude: Regras Duras, Calibração de Limiares e Modelos de ML por Canal

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-2.x-FFF000?style=flat&logo=duckdb&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interativo-3F4F75?style=flat&logo=plotly&logoColor=white)
![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9?style=flat)
![Status](https://img.shields.io/badge/Status-Fases%201%20a%203%20Conclu%C3%ADdas-059669?style=flat)

Simulação prática e reproduzível de um **motor antifraude transacional**, cobrindo desde a ingestão de **24,38 milhões de transações** até a engenharia de variáveis *point-in-time*, descoberta e calibração de limiares para **regras duras** e comparação justa contra **Random Forest** e **Rede Neural (MLP)** — avaliando cada canal isoladamente pelo equilíbrio entre **Falso Positivo (`FP` / `FPR %`)**, **Falso Negativo (`FN` / `FNR %`)** e **Ganho Financeiro Líquido (`US$`)**.

---

## Visão Geral & Evolução do Projeto

Em operações de pagamento e prevenção a fraudes, escolher pontos de corte "no olhômetro" gera excesso de bloqueios em clientes legítimos (**Falsos Positivos**) ou deixa passar prejuízos evitáveis (**Falsos Negativos**). Além disso, canais diferentes (`Online`, `Chip` e `Swipe`) têm dinâmicas de ataque completamente distintas.

Neste projeto construímos um pipeline completo em 3 fases:
1. **Fase 1 — Ingestão & EDA Interativa:** Conversão dos dados brutos para Parquet ZSTD via DuckDB e diagnóstico completo da base IBM.
2. **Fase 2 — Variáveis *Point-in-Time* & Descoberta de Regras por Canal:** Construção de 24 atributos estritamente no passado (zero *data leakage*), ranqueamento univariado (`IV`, `ROC-AUC`, `KS`, `Lift`), mineração de regras com Árvores de Decisão Rasas / Ensemble e simulação de combinação em `OR`.
3. **Fase 3 — Regras Duras vs Random Forest vs Rede Neural (MLP):** Treinamento isolado por canal, calibração de limiares na Validação (**FPR Pareado** e **Ótimo Financeiro**) e comparação *Out-of-Time* em **FP vs FN**.

---

## Base de Dados & Fase 1 (EDA Inicial)

O projeto utiliza a base sintética transacional da **IBM** (*Credit Card Transactions*), publicada por Erik Altman no Kaggle:
- **Fonte:** [ealtman2019/credit-card-transactions](https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions)

| Arquivo bruto (`data/raw/`) | Tabela processada (`data/processed/`) | Registros | Descrição |
| :--- | :--- | ---: | :--- |
| `credit_card_transactions-ibm_v2.csv.zip` | `transactions.parquet` | 24.386.900 | Transações com timestamp, valor, canal, MCC, local, erros e alvo (`is_fraud`) |
| `sd254_cards.xls` *(CSV UTF-8)* | `cards.parquet` | 6.146 | Bandeira, tipo (crédito/débito), chip, limite de crédito e flags |
| `sd254_users.xls` *(CSV UTF-8)* | `users.parquet` | 2.000 | Localização residencial, renda, dívida total e FICO Score |

> **Nota:** Os arquivos em `data/` e `.venv/` são ignorados via `.gitignore` devido ao tamanho (>275 MB compactado / ~288 MB em Parquet ZSTD).

### Principais Achados da Fase 1
- **Volumetria e Desbalanceamento:** **24.386.900 transações** (`1991-01-02` a `2020-02-28`), com **29.757 fraudes (0,1220%)** e **100% de cobertura nos joins** entre transações, cartões e clientes.
- **Volume Financeiro e Estornos:** **US$ 1,19 bilhão** em compras positivas (**US$ 3,55 milhões** em fraudes) e **1.244.683 estornos** (`amount < 0`, sendo **1.125** marcados como fraude), filtrados na etapa de decisão para focar compras (`amount > 0`).
- **Ticket (compras > 0):** Fraudes têm média de **US$ 123,98** (mediana **US$ 75,48**) vs **US$ 51,42** (mediana **US$ 33,15**) nas legítimas.
- **Ondas de Fraude e Ano Parcial:** O ano de `2020` vai apenas até fevereiro (`336.500` tx) e possui `0` fraudes rotuladas; além disso, cada canal apresenta ondas temporais próprias.

📄 **Relatório Interativo Fase 1:** [`reports/eda_inicial_fraude_ibm.html`](reports/eda_inicial_fraude_ibm.html)

---

## Splits Temporais Isolados por Canal (Zero Data Leakage)

Para evitar qualquer vazamento temporal (*data leakage*) e garantir contexto justo dentro de cada modalidade de pagamento, o fluxo foi separado por canal (`use_chip`):

| Canal | Treino (Descoberta / Ajuste) | Validação (Calibração de Limiares) | Teste Cego (*Out-of-Time*) | Observação Temporal |
| :--- | :--- | :--- | :--- | :--- |
| **`Online Transaction`** | `2012–2014` (`574.897` tx \| `3.417` fr) | `2015` (`211.360` tx \| `2.675` fr) | `2016` (`213.058` tx \| `2.946` fr) | `2017` e `2019` possuem `0` fraudes online na base |
| **`Chip Transaction`** | `2015–2017` (`3.417.944` tx \| `825` fr) | `2018` (`1.148.422` tx \| `2.065` fr) | `2019` (`1.150.239` tx \| `1.857` fr) | Chip inicia em `2015`; forte migração para compras internacionais em `2017–2019` |
| **`Swipe Transaction`** | `2015–2017` (`825.403` tx \| `436` fr) | `2018` (`276.340` tx \| `231` fr) | `2019` (`275.898` tx \| `176` fr) | Pós-adoção do chip; migração de fraudes domésticas (`2015–2016`) para internacionais (`2017–2019`) |

---

## Fase 2 — Variáveis *Point-in-Time* & Descoberta de Regras Duras

Em [`src/build_features.py`](src/build_features.py) (com `2011` usado como janela de aquecimento para históricos e contadores), foram construídos **24 atributos estritamente no passado** via DuckDB (`0` nulos/NaN/Inf em todos os Parquets gerados):
- **Valor & Desvio:** `amount`, `amount_to_limit_ratio`, `amount_vs_card_avg`, `amount_zscore_card`, `is_new_max_30tx`.
- **Velocidade & Burst:** `mins_since_prev_tx`, `tx_count_15m`, `tx_count_1h`, `tx_count_24h`, `amt_sum_1h`, `amt_sum_24h`.
- **Geografia, Horário & Ineditismo:** `is_international`, `is_other_us_state`, `is_night_tx`, `hour`, `is_new_state_for_user`, `is_new_mcc_for_user`, `is_new_merchant_for_user`, `state_changed_6h` *(atributos presenciais excluídos no canal Online)*.
- **Histórico de Erros (sem leakage):** `errors_count_1h`, `errors_count_24h` (contagem de erros apenas de transações *anteriores* do cartão).
- **Risco Histórico de MCC (`mcc_fraud_rate_train`):** Target Encoding com suavização Bayesiana (`m = 500`) calculado exclusivamente no `train` de cada canal em [`src/discover_rules.py`](src/discover_rules.py).

A partir dessas variáveis, extraímos regras candidatas com **Árvores de Decisão Rasas (`max_depth=2, 3`)**, **Ensemble (`RandomForest d=3`)** e **Regras de Referência**, medindo seu impacto individual e em combinação gulosa `OR`.

📄 **Relatório Interativo Fase 2:** [`reports/fase2_variaveis_e_regras_por_canal.html`](reports/fase2_variaveis_e_regras_por_canal.html) · 📊 **JSON:** [`reports/regras_candidatas_por_canal.json`](reports/regras_candidatas_por_canal.json)

---

## Fase 3 — Regras Duras vs Random Forest vs Rede Neural (MLP)

Em [`src/compare_models.py`](src/compare_models.py), treinamos dois modelos para competir diretamente com as Regras Duras dentro de cada canal:
- **Random Forest:** `150` árvores (`max_depth=14`, `min_samples_leaf=20`, `class_weight="balanced_subsample"`), usando 100% das fraudes de treino + até `250.000` transações legítimas.
- **Rede Neural (MLP):** `MLPClassifier` (`(64, 32)`, `relu`, `adam`, `early_stopping=True`), com `log1p` nas variáveis de cauda pesada, `StandardScaler` ajustado apenas no treino e ajuste Bayesiano de *prior-odds* nas probabilidades.

### Premissas de Calibração & Custo Financeiro
Todos os limiares foram escolhidos **exclusivamente na Validação** e congelados para o **Teste *Out-of-Time*** usando a mesma função de custo:
- **Falso Negativo (`FN`):** `100%` do valor da fraude não bloqueada.
- **Falso Positivo (`FP`):** `2%` de margem perdida sobre o valor legítimo bloqueado + `US$ 2,00` de custo operacional/fricção por alerta.
- **Ganho Líquido:** $\text{Fraude Evitada (TP)} - \text{Custo Total de FP}$.
- **Dois pontos de corte avaliados por modelo:**
  1. **FPR Pareado:** mesmo teto de `FPR (%)` do Motor de Regras `OR` na Validação, para comparar diretamente quem gera menos Falsos Negativos (`FN`) com a mesma fricção.
  2. **Ótimo Financeiro (`$`):** corte que maximiza o `Ganho Líquido` na Validação.

### Resultados no Teste *Out-of-Time* por Canal

#### 1. `Online Transaction` (Teste `2016`: `213.058` tx | `2.946` fraudes) — **Modelos de ML vencem com folga**
*(ROC-AUC Teste: Random Forest `0,9867` · PR-AUC `0,7169` | Rede Neural MLP `0,9842` · PR-AUC `0,7748`)*

| Abordagem | FP (Teste) | FPR (Teste) | FN (Teste) | FNR (Teste) | Ganho Líquido (Teste) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Melhor Regra Individual (`REF02`) | 2.640 | 1,257% | 1.021 | 34,66% | US$ 300.116 |
| Motor Regras `OR` (`2` regras) | 2.878 | 1,370% | 707 | 24,00% | US$ 333.575 |
| **Random Forest (FPR Pareado)** | **2.745** | **1,306%** | **475** | **16,12%** | **US$ 362.017** |
| Rede Neural MLP (FPR Pareado) | 2.820 | 1,342% | 535 | 18,16% | US$ 352.184 |
| Random Forest (Ótimo `$`) | 3.270 | 1,556% | 436 | 14,80% | US$ 364.749 |
| **Rede Neural MLP (Ótimo `$`)** | **4.829** | **2,298%** | **395** | **13,41%** | **US$ 365.073** |

#### 2. `Chip Transaction` (Teste `2019`: `1.150.239` tx | `1.857` fraudes) — **Regras Duras vencem sob *Concept Drift***
*(ROC-AUC Teste: Random Forest `0,9978` · PR-AUC `0,4099` | Rede Neural MLP `0,9974` · PR-AUC `0,6139`)*

| Abordagem | FP (Teste) | FPR (Teste) | FN (Teste) | FNR (Teste) | Ganho Líquido (Teste) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Motor Regras `OR` (`is_international == 1`)** | **8.999** | **0,784%** | **0** | **0,00%** | **US$ 131.837** |
| Random Forest (Ótimo `$`) | 6.650 | 0,579% | 127 | 6,84% | US$ 125.675 |
| Random Forest (FPR Pareado) | 7.819 | 0,681% | 87 | 4,68% | US$ 123.780 |
| Rede Neural MLP (Ótimo `$`) | 9.709 | 0,846% | 68 | 3,66% | US$ 118.503 |
| Rede Neural MLP (FPR Pareado) | 7.802 | 0,679% | 133 | 7,16% | US$ 117.983 |

#### 3. `Swipe Transaction` (Teste `2019`: `275.898` tx | `176` fraudes) — **Regras Duras vencem sob *Concept Drift***
*(ROC-AUC Teste: Random Forest `0,9557` · PR-AUC `0,0572` | Rede Neural MLP `0,9610` · PR-AUC `0,0940`)*

| Abordagem | FP (Teste) | FPR (Teste) | FN (Teste) | FNR (Teste) | Ganho Líquido (Teste) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Motor Regras `OR` (`is_international == 1`)** | **1.165** | **0,423%** | **0** | **0,00%** | **US$ 11.340** |
| Rede Neural MLP (Ótimo `$`) | 849 | 0,308% | 108 | 61,36% | US$ 5.241 |
| Rede Neural MLP (FPR Pareado) | 1.055 | 0,383% | 98 | 55,68% | US$ 4.631 |
| Random Forest (Ótimo `$`) | 417 | 0,151% | 129 | 73,30% | US$ 2.513 |
| Random Forest (FPR Pareado) | 1.104 | 0,400% | 109 | 61,93% | US$ 1.361 |

### Síntese: O que os experimentos mostraram
- **Em regime estável (`Online`):** Random Forest e MLP dominam — com a **mesma fricção (`FPR ~1,31%–1,34%`)**, reduzem os Falsos Negativos de `707` para `475` (`RF`) e `535` (`MLP`), elevando o ganho líquido em cerca de **+US$ 28 mil a +US$ 31 mil** no Teste.
- **Sob *Concept Drift* abrupto (`Chip` e `Swipe`):** No treino (`2015–2017`) predominavam fraudes domésticas; em `2018–2019` quase 100% migraram para o exterior. Os modelos presos ao padrão histórico deixaram passar até `73,30%` de FNs no `Swipe`, enquanto a regra explícita `is_international == 1` zerou o FN no Teste (`0,00%`) em ambos os canais.
- **Conclusão prática:** Na vida real, **Regras Duras + Modelos de ML são complementares** — regras explícitas funcionam como rede de proteção contra novos vetores de ataque e *concept drift*, enquanto modelos capturam interações não lineares em cenários estáveis.

📄 **Relatório Interativo Fase 3:** [`reports/fase3_regras_vs_rf_vs_nn.html`](reports/fase3_regras_vs_rf_vs_nn.html) · 📊 **JSON:** [`reports/fase3_comparacao_modelos.json`](reports/fase3_comparacao_modelos.json)

---

## Estrutura do Repositório

```text
motor-antifraude/
├── data/
│   ├── raw/                                     # Dados brutos do Kaggle (não versionado)
│   └── processed/                               # Parquets ZSTD e features por canal (não versionado)
├── reports/
│   ├── eda_inicial_fraude_ibm.html              # Relatório interativo da Fase 1 (EDA)
│   ├── fase2_variaveis_e_regras_por_canal.html  # Relatório interativo da Fase 2 (FP vs FN por canal)
│   ├── fase3_regras_vs_rf_vs_nn.html            # Relatório interativo da Fase 3 (Regras vs RF vs MLP)
│   ├── regras_candidatas_por_canal.json         # Métricas e regras candidatas da Fase 2
│   └── fase3_comparacao_modelos.json            # Curvas DET, métricas e importâncias da Fase 3
├── src/
│   ├── prepare_data.py                          # Ingestão DuckDB -> Parquet ZSTD + validação
│   ├── build_eda_report.py                      # Agregações DuckDB + geração do HTML da Fase 1
│   ├── build_features.py                        # Engenharia de 24 variáveis point-in-time por canal
│   ├── discover_rules.py                        # Ranking, árvores rasas, regras OR e HTML da Fase 2
│   └── compare_models.py                        # Treino RF & MLP, calibração de limiares e HTML da Fase 3
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## Como Executar Localmente

1. **Instale as dependências com `uv`:**
   ```bash
   uv sync
   ```

2. **Baixe os dados do Kaggle** ([link](https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions)) e coloque os arquivos em `data/raw/`:
   - `credit_card_transactions-ibm_v2.csv.zip`
   - `sd254_cards.xls`
   - `sd254_users.xls`

3. **Execute o pipeline completo:**
   ```bash
   # Fase 1: Conversão para Parquet e EDA inicial
   uv run python src/prepare_data.py
   uv run python src/build_eda_report.py

   # Fase 2: Variáveis point-in-time e descoberta de regras por canal
   uv run python src/build_features.py
   uv run python src/discover_rules.py

   # Fase 3: Random Forest & Rede Neural MLP vs Regras Duras
   uv run python src/compare_models.py
   ```

*(Para regenerar apenas os HTMLs das Fases 2 e 3 a partir dos JSONs salvos em ~1s, use `--from-json` em `discover_rules.py` ou `compare_models.py`.)*

---

## Roadmap do Projeto

- [x] **Fase 1:** Ingestão em Parquet (DuckDB) & Relatório HTML Interativo de EDA
- [x] **Fase 2:** Engenharia de variáveis *point-in-time* por canal e descoberta de regras duras (FP vs FN)
- [x] **Fase 3:** Modelos **Random Forest** e **Rede Neural (MLP)** vs **Regras Duras** em Teste *Out-of-Time*
- [ ] **Fase 4:** Otimização avançada de limiares das regras (Percentis, Custo Financeiro, Fronteira de Pareto) & Simulação de Motor Híbrido (Regras + Score ML)
