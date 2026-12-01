# vec_eval

開源自架 **向量檢索（ANN）＋ 全文檢索（FTS / BM25）** 資料庫基準評測框架，用於在公平硬體配額下系統性評估 **PostgreSQL (`pgvector` + 原生 `tsvector`/GIN)**、**MongoDB (Community + `mongot`)** 與 **Elasticsearch（免費 Basic）**。

- **目標規模**：100 萬筆以上文件、**1024 維向量**、中英混合原文直接寫入
- **資源公平基準**：每分片節點統一 **`4 vCPU / 16 GiB RAM`**（MongoDB 為 `mongod 1.5C/4G + mongot 2.5C/12G` 合計）
- **全程觀測指標**：Latency（p50/p95/p99）、QPS、Recall@K、Hit Rate、秒級可見延遲（Freshness）、四段 Metadata Filter（50% → 0.1%）、以及每秒採集的 **CPU / Memory 與分片偏斜（Skew）**
- **環境零門檻**：100% 開源免費、支援本地 Docker Compose 與 Kubernetes Helm Charts、使用標準 `python3 -m venv` + `pip`（**不依賴 `uv`**）

---

## 文件導覽（Documentation Map）

| 文件 | 內容摘要 | 什麼時候看這份文件 |
| :--- | :--- | :--- |
| **[docs/runbook.md](docs/runbook.md)** | Stage 0–6 逐步操作指令、每項實驗該觀察的指標、異常紅旗與常見排錯 | **要開始跑實驗、解讀報表與排查環境問題時** |
| **[docs/experiment_design.md](docs/experiment_design.md)** | Phase 1 單節點（`4C / 16G`）實驗設計、雙軌資料集、A1–A4 與 B1–B5 測試矩陣 | 要理解單機測試方法論、資源切分原則與評測規格時 |
| **[docs/sharding_experiment_design.md](docs/sharding_experiment_design.md)** | Phase 2 水平分片（`S = 1 / 2 / 4`）設計：Strong/Weak Scaling、路由策略與熱點偏斜 | 資料量超過單機 RAM、規劃多節點分片評測時 |
| **[docs/architecture.md](docs/architecture.md)** | 程式碼架構圖、模組職責、Adapter 介面、ShardedRouter、監控器與 YAML 設定說明 | 要擴充新 DB、修改壓測邏輯或客製報表時 |

---

## 5 分鐘快速開始（本地 10K 試跑）

### 1. 安裝環境（Python 3.11 – 3.13）

```bash
make setup
source .venv/bin/activate
```

> 若無法使用 `make`，改用手動標準指令：
> `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install --no-deps -e .`

### 2. 準備測試資料集（二選一或兩者皆跑）

```bash
# Track 1（公開中英 1024d，免 GPU 直接串流下載 + 自動算 Ground Truth）
vec-eval prepare-public --config configs/dataset_public.yaml --total-docs 10000

# Track 2（你手上的 2 欄脫敏 CSV：chunk_content, chunk_embedding → 10K 原始 + 1M 擴增）
vec-eval augment-prod --config configs/dataset_prod.yaml --csv-path data/raw/prod_10k.csv
vec-eval build-gt \
  --docs data/processed/track2_prod/docs_10k.parquet \
  --queries data/processed/track2_prod/queries_10k.parquet \
  --output data/processed/track2_prod/ground_truth_10k.parquet
```

### 3. 逐一啟動 DB 並執行評測（自動透過 `docker stats` 監控 CPU & Memory）

```bash
# PostgreSQL
docker compose -f infra/docker-compose/docker-compose.postgres.yml up -d
vec-eval run --config configs/benchmark_public_10k.yaml --db postgres
docker compose -f infra/docker-compose/docker-compose.postgres.yml down -v

# MongoDB (mongod + mongot)
docker compose -f infra/docker-compose/docker-compose.mongodb.yml up -d
vec-eval run --config configs/benchmark_public_10k.yaml --db mongodb
docker compose -f infra/docker-compose/docker-compose.mongodb.yml down -v

# Elasticsearch
docker compose -f infra/docker-compose/docker-compose.elasticsearch.yml up -d
vec-eval run --config configs/benchmark_public_10k.yaml --db elasticsearch
docker compose -f infra/docker-compose/docker-compose.elasticsearch.yml down -v

# 產出跨 DB 比較報表與圖表
vec-eval report --results-dir results --output-dir reports
```

完整的 Kubernetes 1M 正式壓測、量化對照（B5）與多分片 Sharding（Phase 2）指令，請見 **[docs/runbook.md](docs/runbook.md)**。

---

## 專案目錄結構

```text
vec_eval/
├── docs/
│   ├── experiment_design.md          # Phase 1 單節點實驗設計（已定案）
│   ├── sharding_experiment_design.md # Phase 2 多分片 Sharding 實驗設計
│   ├── runbook.md                    # Stage 0-6 實操指令、數據判讀與排錯手冊
│   └── architecture.md               # 程式架構、模組職責與設定檔規格
├── configs/
│   ├── dataset_public.yaml           # Track 1 公開中英 1024d 資料集設定
│   ├── dataset_prod.yaml             # Track 2 兩欄 CSV 擴增設定
│   ├── benchmark_10k.yaml            # 本地 Docker 10K（Production Track 2a）
│   ├── benchmark_public_10k.yaml     # 本地 Docker 10K（Public Track 1）
│   ├── benchmark_1m.yaml             # K8s 單節點 1M（Production Track 2b）
│   ├── benchmark_public_1m.yaml      # K8s 單節點 1M（Public Track 1）
│   └── benchmark_sharded_4x.yaml     # K8s 4-Shard 水平分片壓測設定
├── infra/
│   ├── docker-compose/               # 本地 Docker Compose（PG / MongoDB+mongot / ES）
│   └── charts/                       # K8s Helm Charts（支援 shardCount=1|2|4）
│       ├── vec-eval-postgres/
│       ├── vec-eval-mongodb/
│       ├── vec-eval-elasticsearch/
│       └── vec-eval-runner/          # 內建 K8s Metrics RBAC 與 DB Pod 反親和性
├── src/vec_eval/
│   ├── cli.py                        # Typer CLI 入口（vec-eval）
│   ├── config.py                     # Pydantic v2 設定驗證模型
│   ├── runner.py                     # 單節點與多分片 Benchmark 流程編排器
│   ├── adapters/                     # base / factory / postgres / mongodb / elasticsearch / sharded_router
│   ├── data/                         # common / metadata / augment_prod / prepare_public / ground_truth
│   ├── metrics/                      # eval_metrics / monitor（Docker, K8s, Prometheus + Skew）
│   ├── workloads/                    # common / ingestion (A1-A4) / retrieval (B1-B4) / sharding (S3, S5)
│   └── reports/                      # common / reporter (Phase 1) / sharding_reporter (Phase 2)
├── tests/                            # conftest / test_config_and_monitor / test_data_pipelines / test_workloads_and_reports
├── Dockerfile                        # K8s Runner 映像檔（標準 pip + kubectl）
├── Makefile                          # setup / test / lint / helm-lint 捷徑
├── pyproject.toml                    # 套件定義與 ruff / pytest 設定
├── requirements.txt                  # 核心依賴（純標準 pip）
├── requirements-ml.txt               # 選配：faiss-cpu + sentence-transformers
└── requirements-dev.txt              # 開發：pytest + ruff
```
