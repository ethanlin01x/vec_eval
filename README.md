# vec_eval

開源自架向量與全文檢索資料庫基準評測框架，針對 **PostgreSQL (`pgvector` + 原生 `tsvector`/GIN)**、**MongoDB (Community + `mongot`)** 與 **Elasticsearch (免費 Basic)** 在 **1M+ 筆、1024 維向量、中英混合原文** 規模下，進行：

- **Phase 1（單節點基準 `4 CPU / 16 GiB`）**：Ingestion（A1–A3）、Retrieval（B1–B4）、秒級即時可見性（Freshness）、四段 Metadata Filter、量化壓縮與每秒 CPU / Memory 資源監控（詳見 [docs/experiment_design.md](docs/experiment_design.md)）。
- **Phase 2（大規模水平分片 Sharding `S = 1 / 2 / 4`）**：Strong / Weak Scaling、`Hash(doc_id)` Scatter-Gather vs. `Hash(tenant_id)` Targeted Routing、熱點租戶爆量（S3）、跨分片 Recall 與 BM25 IDF 漂移（S5）、每分片 CPU / Memory 偏斜監控（詳見 [docs/sharding_experiment_design.md](docs/sharding_experiment_design.md)）。
- **完整操作與數據判讀手冊**：一步步執行 Stage 0–5 實驗與解讀各項指標，請直接參考 **[docs/runbook.md](docs/runbook.md)**。

---

## 1. 環境安裝（標準 Python `venv` + `pip`，不需 `uv`）

需要 **Python 3.11 – 3.13**：

```bash
# 方式 A：使用 Makefile 一鍵建立 .venv 並安裝
make setup          # 一般執行環境
make setup-dev      # 含 pytest / ruff
make setup-ml       # 含 faiss-cpu（加速 Exact Ground Truth）與 sentence-transformers

# 方式 B：手動標準 pip 安裝
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps -e .
```

啟動虛擬環境後即可直接使用 `vec-eval` 指令（或 `.venv/bin/vec-eval`）。

---

## 2. 準備雙軌資料集

### Track 1：網路公開中英 1024d 資料集（預設免 GPU、直接串流下載）

採用 Hugging Face 公開免授權資料集 **`CohereLabs/wikipedia-2023-11-embed-multilingual-v3`**（內建 1024 維 `float32` 向量，含 277 萬筆中文 `zh` + 4,148 萬筆英文 `en`），一條指令自動完成下載、Metadata 合成與 Exact KNN Ground Truth：

```bash
# 10K 快速驗證版（本地 Docker Compose 測試）
vec-eval prepare-public --config configs/dataset_public.yaml --total-docs 10000

# 1M 正式壓測版（K8s 壓測，免 GPU 直接串流寫入 Parquet）
vec-eval prepare-public --config configs/dataset_public.yaml --total-docs 1000000
```

> 若要改用本機 `BAAI/bge-m3` 重新編碼，安裝 `pip install -r requirements-ml.txt` 後加上 `--source bge-m3`。

### Track 2：Production 2 欄 CSV（`chunk_content, chunk_embedding`）→ 10K 原始 + 1M 科學擴增

```bash
# 1. 將脫敏 CSV 放至 data/raw/prod_10k.csv 並執行科學擴增
vec-eval augment-prod --config configs/dataset_prod.yaml --csv-path data/raw/prod_10k.csv

# 2. 計算 Exact KNN Ground Truth（10K 與 1M）
vec-eval build-gt \
  --docs data/processed/track2_prod/docs_10k.parquet \
  --queries data/processed/track2_prod/queries_10k.parquet \
  --output data/processed/track2_prod/ground_truth_10k.parquet

vec-eval build-gt \
  --docs data/processed/track2_prod/docs_1m.parquet \
  --queries data/processed/track2_prod/queries_1m.parquet \
  --output data/processed/track2_prod/ground_truth_1m.parquet
```

---

## 3. 啟動資料庫（每分片統一 `4 CPU / 16 GiB RAM`）

> 壓測時每次請**僅部署／施壓單一待測資料庫**，確保 I/O 與網路不受干擾。

### A. 本地 Docker Compose（Phase 1 本地 10K 驗證）

```bash
docker compose -f infra/docker-compose/docker-compose.postgres.yml up -d
docker compose -f infra/docker-compose/docker-compose.mongodb.yml up -d
docker compose -f infra/docker-compose/docker-compose.elasticsearch.yml up -d
```

### B. Kubernetes Helm Charts（Phase 1 單節點 & Phase 2 多分片）

```bash
kubectl create namespace vec-eval

# Phase 1 單節點（shardCount=1，每 DB 4 CPU / 16 GiB）
helm upgrade --install vec-pg infra/charts/vec-eval-postgres -n vec-eval --set shardCount=1
helm upgrade --install vec-mongo infra/charts/vec-eval-mongodb -n vec-eval --set shardCount=1
helm upgrade --install vec-es infra/charts/vec-eval-elasticsearch -n vec-eval --set shardCount=1

# Phase 2 多分片水平擴展（例 shardCount=4，每 DB 總計 16 CPU / 64 GiB）
helm upgrade --install vec-pg infra/charts/vec-eval-postgres -n vec-eval --set shardCount=4
helm upgrade --install vec-mongo infra/charts/vec-eval-mongodb -n vec-eval --set shardCount=4
helm upgrade --install vec-es infra/charts/vec-eval-elasticsearch -n vec-eval --set shardCount=4

# 部署 Benchmark Runner（內建 K8s Metrics RBAC 採集 CPU/Memory + DB Pod 反親和性）
helm upgrade --install vec-runner infra/charts/vec-eval-runner -n vec-eval \
  --set image.repository=<your-registry>/vec-eval-runner \
  --set image.tag=latest
```

---

## 4. 執行 Benchmark 與產出報表（含 CPU / Memory 與分片偏斜監控）

```bash
# Phase 1：公開 10K 本地測試（自動透過 docker stats 每秒監控 CPU & Memory）
vec-eval run --config configs/benchmark_public_10k.yaml --db postgres
vec-eval run --config configs/benchmark_public_10k.yaml --db mongodb
vec-eval run --config configs/benchmark_public_10k.yaml --db elasticsearch

# Phase 1：1M K8s 正式壓測 + 量化對照（B5）
vec-eval run --config configs/benchmark_1m.yaml --db postgres --quantization fp16
vec-eval run --config configs/benchmark_1m.yaml --db elasticsearch --quantization int8
vec-eval run --config configs/benchmark_1m.yaml --db mongodb --quantization int8

# Phase 2：4-Shard 分片壓測（對比 Hash(doc_id) vs Hash(tenant_id) + S3 熱點爆量 + S5 跨分片一致性）
vec-eval run --config configs/benchmark_sharded_4x.yaml --db postgres --routing doc_id --phases a1,a3,b1,b2,b3,b4,s3,s5
vec-eval run --config configs/benchmark_sharded_4x.yaml --db postgres --routing tenant_id --phases a1,a3,b1,b2,b3,b4,s3,s5

# 彙整報表與圖表
vec-eval report --results-dir results --output-dir reports
vec-eval report-sharded --results-dir results --output-dir reports
```
