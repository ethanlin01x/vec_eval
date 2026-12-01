# vec_eval

開源自架向量與全文檢索資料庫基準評測框架，針對 **PostgreSQL (`pgvector` + 原生 `tsvector`/GIN)**、**MongoDB (Community + `mongot`)** 與 **Elasticsearch (免費 Basic)** 在 **1M+ 筆、1024 維向量、中英混合原文** 規模下的 **Ingestion**、**Retrieval**、**秒級即時可見性**、**Metadata Filter** 以及 **CPU / Memory 資源消耗** 進行公平對比。

詳細實驗設計請見 [docs/experiment_design.md](docs/experiment_design.md)。

---

## 1. 環境安裝

```bash
# 核心安裝（含 DB clients、指標與 CPU/Memory 監控、圖表產出）
uv sync --extra dev

# 若要執行 Track 1 公開資料向量化（BGE-M3）或使用 FAISS 加速 Ground Truth 計算
uv sync --extra ml --extra dev
```

---

## 2. 準備雙軌資料集

### Track 2：Production 2 欄 CSV（`chunk_content, chunk_embedding`）→ 10K 原始 + 1M 科學擴增

1. 將你的脫敏 CSV 放至 `data/raw/prod_10k.csv`（或透過 `--csv-path` 指定）。
2. 執行擴增與標準化管線：

```bash
uv run vec-eval augment-prod \
  --config configs/dataset_prod.yaml \
  --csv-path data/raw/prod_10k.csv
```

3. 計算 Exact KNN Ground Truth（含無過濾 + 50% / 10% / 1% / 0.1% 四段過濾）：

```bash
# 10K 本地驗證集
uv run vec-eval build-gt \
  --docs data/processed/track2_prod/docs_10k.parquet \
  --queries data/processed/track2_prod/queries_10k.parquet \
  --output data/processed/track2_prod/ground_truth_10k.parquet

# 1M 正式壓測集
uv run vec-eval build-gt \
  --docs data/processed/track2_prod/docs_1m.parquet \
  --queries data/processed/track2_prod/queries_1m.parquet \
  --output data/processed/track2_prod/ground_truth_1m.parquet
```

### Track 1：網路公開中英 1024d 資料集（預設免 GPU、直接串流下載）

預設採用 Hugging Face 公開免授權資料集 **`CohereLabs/wikipedia-2023-11-embed-multilingual-v3`**（內建 1024 維 `float32` 向量，含 277 萬筆中文 `zh` + 4,148 萬筆英文 `en` 維基段落），一條指令同時完成下載、Metadata 合成與 Exact KNN Ground Truth 計算：

```bash
# 10K 快速驗證版（本地 Docker Compose 測試，免 GPU 約數十秒完成）
uv run vec-eval prepare-public --config configs/dataset_public.yaml --total-docs 10000

# 1M 正式壓測版（K8s 4 CPU / 16 GiB 測試，免 GPU 直接串流寫入 Parquet）
uv run vec-eval prepare-public --config configs/dataset_public.yaml --total-docs 1000000

# 執行公開資料集 Benchmark（自動監控 CPU & Memory）
uv run vec-eval run --config configs/benchmark_public_10k.yaml --db postgres
uv run vec-eval run --config configs/benchmark_public_10k.yaml --db mongodb
uv run vec-eval run --config configs/benchmark_public_10k.yaml --db elasticsearch
```

> 若想改用本機 `BAAI/bge-m3` 重新編碼，可加上 `--source bge-m3`（需先 `uv sync --extra ml`）。

---

## 3. 啟動資料庫（統一 `4 CPU / 16 GiB RAM` 配額）

> 為確保公平，每次壓測請**只啟動單一待測資料庫**。

### A. 本地 Docker Compose（開發 & 10K 驗證）

```bash
# PostgreSQL (4 CPU / 16 GiB)
docker compose -f infra/docker-compose/docker-compose.postgres.yml up -d

# MongoDB Community + mongot (1.5C/4G + 2.5C/12G = 4 CPU / 16 GiB)
docker compose -f infra/docker-compose/docker-compose.mongodb.yml up -d

# Elasticsearch (4 CPU / 16 GiB, Heap 6G + Off-heap 10G)
docker compose -f infra/docker-compose/docker-compose.elasticsearch.yml up -d
```

### B. Kubernetes Helm Charts（正式 1M+ 壓測）

```bash
kubectl create namespace vec-eval

# 逐一部署待測 DB（所有 Chart 皆強制 Guaranteed QoS: 4 CPU / 16 GiB）
helm upgrade --install vec-pg infra/charts/vec-eval-postgres -n vec-eval
helm upgrade --install vec-mongo infra/charts/vec-eval-mongodb -n vec-eval
helm upgrade --install vec-es infra/charts/vec-eval-elasticsearch -n vec-eval

# 部署 Benchmark Runner（內建 Metrics RBAC 採集 CPU/Memory + DB Pod 反親和性）
helm upgrade --install vec-runner infra/charts/vec-eval-runner -n vec-eval \
  --set image.repository=<your-registry>/vec-eval-runner \
  --set image.tag=latest
```

---

## 4. 執行 Benchmark 與產出報表（含 CPU / Memory 監控）

```bash
# 本地 10K 驗證（自動以 docker stats 每秒採集 CPU & Memory）
uv run vec-eval run --config configs/benchmark_10k.yaml --db postgres
uv run vec-eval run --config configs/benchmark_10k.yaml --db mongodb
uv run vec-eval run --config configs/benchmark_10k.yaml --db elasticsearch

# 1M 量化對照測試（B5）
uv run vec-eval run --config configs/benchmark_1m.yaml --db postgres --quantization fp16
uv run vec-eval run --config configs/benchmark_1m.yaml --db elasticsearch --quantization int8
uv run vec-eval run --config configs/benchmark_1m.yaml --db mongodb --quantization int8

# 彙整跨 DB 對比報表與圖表（Latency / Recall / Freshness / CPU & Memory）
uv run vec-eval report --results-dir results --output-dir reports
```
