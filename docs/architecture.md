# 系統與程式碼架構說明（Architecture）

本文件面向需要閱讀、維護或擴充 `vec_eval` 程式碼的工程師，說明資料流、核心模組職責、三家 DB Adapter 的實作映射、分片路由器機制與設定檔結構。

---

## 1. 整體資料流與元件架構

```mermaid
flowchart LR
    subgraph DataLayer["1. 資料準備層 (vec_eval.data)"]
        T1["Track 1: prepare_public.py\n(HF CohereLabs 1024d zh+en)"]
        T2["Track 2: augment_prod.py\n(2欄 CSV -> 10K & 1M 科學擴增)"]
        GT["ground_truth.py\n(FAISS / NumPy Exact KNN)"]
        T1 --> PQ["Standardized Parquet\ndocs / queries / gt"]
        T2 --> PQ
        PQ --> GT --> PQ
    end

    subgraph ExecLayer["2. 執行編排層 (cli / config / runner)"]
        CLI["cli.py (Typer)"] --> CFG["config.py (Pydantic v2)"]
        CFG --> RUN["runner.py (run_benchmark)"]
        RUN --> FAC["adapters/factory.py"]
        RUN --> MON["metrics/monitor.py\n(1s 背景 CPU/RAM/Skew)"]
        RUN --> WL["workloads/\nA1-A4 / B1-B4 / S3, S5"]
    end

    subgraph DBLayer["3. 資料庫抽象層 (vec_eval.adapters)"]
        FAC --> PG["PostgresAdapter\n(pgvector + tsvector/GIN)"]
        FAC --> MG["MongoDBAdapter\n(mongod + mongot)"]
        FAC --> ES["ElasticsearchAdapter\n(HNSW + BM25 cjk)"]
        FAC --> SH["ShardedAdapter\n(Hash Router + Scatter-Gather)"]
        SH --> PG
        SH --> MG
    end

    subgraph ReportLayer["4. 結果與報表層 (vec_eval.reports)"]
        RUN --> OUT["results/<run_id>/\nsummary.json + resources/*.jsonl"]
        OUT --> R1["reporter.py\n(Phase 1 comparison_report.md)"]
        OUT --> R2["sharding_reporter.py\n(Phase 2 sharding_report.md)"]
    end

    PQ --> WL
    WL --> DBLayer
    MON -.-> DBLayer
```

---

## 2. 模組職責總覽

| 模組路徑 | 職責 | 關鍵類別／函式 |
| :--- | :--- | :--- |
| `src/vec_eval/config.py` | 強型別 YAML 設定驗證，啟動前即攔截錯誤欄位與非法數值 | `BenchmarkConfig`, `load_benchmark_config` |
| `src/vec_eval/cli.py` | 薄層 Typer CLI，僅負責參數解析與委派呼叫 | `augment-prod`, `prepare-public`, `build-gt`, `run`, `report`, `report-sharded` |
| `src/vec_eval/runner.py` | 單節點與多分片 Benchmark 主編排器，串接 Adapter、Monitor 與各階段 Workload | `run_benchmark`, `build_monitor` |
| `src/vec_eval/adapters/base.py` | 統一資料庫介面契約與資料結構 | `VectorDBAdapter`, `DocumentRecord`, `SearchHit` |
| `src/vec_eval/adapters/factory.py` | 依 `BenchmarkConfig` 自動建立單節點或多分片（`ShardedAdapter`）實例 | `build_adapter` |
| `src/vec_eval/adapters/sharded_router.py` | PG / MongoDB 多分片並行寫入、Scatter-Gather 與 `tenant_id` 定向路由 | `ShardedAdapter`, `consistent_shard_index` |
| `src/vec_eval/data/common.py` | 共用 L2 正規化、Arrow Schema、中英查詢詞抽取與 Parquet 寫入 | `l2_normalize`, `build_parquet_schema`, `write_queries_parquet` |
| `src/vec_eval/data/metadata.py` | 確定性 Metadata 合成（Zipf 偏斜租戶）與 50%/10%/1%/0.1% 選擇率自動校準 | `synthesize_metadata_batch`, `calibrate_filter_templates` |
| `src/vec_eval/metrics/monitor.py` | 背景每 1 秒採集 Docker / K8s / Prometheus CPU & Memory，並計算分片 Skew | `ResourceMonitor`, `ResourceSample` |
| `src/vec_eval/metrics/eval_metrics.py` | 延遲分位數（p50/p95/p99/QPS）、Recall@K、NDCG@K、MRR@K | `summarize_latencies`, `recall_at_k`, `ndcg_at_k` |
| `src/vec_eval/workloads/ingestion.py` | 寫入類測試：全量匯入（A1）、增量異動（A2）、秒級可見性（A3）、異動退化（A4） | `run_a1_bulk_load`, `run_a2_incremental`, `run_a3_freshness`, `run_a4_post_churn` |
| `src/vec_eval/workloads/retrieval.py` | 檢索類測試：ANN Pareto（B1）、原文分層 FTS（B2）、四段過濾（B3）、併發與邊寫邊讀（B4） | `run_b1_ann_pareto`, `run_b2_fts`, `run_b3_filtered`, `run_b4_concurrency_and_mixed` |
| `src/vec_eval/workloads/sharding.py` | 分片專屬測試：熱點租戶爆量（S3）、跨分片 ANN 過取樣與 ES BM25 DFS 漂移（S5） | `run_s3_hot_tenant_burst`, `run_s5_cross_shard_consistency` |
| `src/vec_eval/reports/` | 將多次執行的 `summary.json` 彙整為 Markdown 表格與 Matplotlib 圖表 | `generate_comparison_report`, `generate_sharding_report` |

---

## 3. 三家 DB Adapter 技術映射表

所有 Workload 皆只呼叫 `VectorDBAdapter` 抽象介面，各引擎底層實作對應如下：

| 抽象操作 | `PostgresAdapter` | `MongoDBAdapter` (`mongot`) | `ElasticsearchAdapter` |
| :--- | :--- | :--- | :--- |
| **全量寫入 (`bulk_insert`)** | `COPY ... FROM STDIN` | `insert_many(..., ordered=False)` | `helpers.bulk` |
| **ANN 索引 (`fp32 / fp16 / int8 / binary`)** | `vector` / `halfvec` / `binary_quantize()::bit` (HNSW) | `$vectorSearch` (`none` / `scalar` / `binary`) | `dense_vector` (`hnsw` / `int8_hnsw` / `bbq_hnsw`) |
| **FTS 原文索引** | Stored `tsvector('simple')` + GIN (`ts_rank_cd`) | `$search` (`lucene.cjk` BM25) | `text` (`cjk` analyzer BM25) |
| **過濾 ANN (`search_ann` + `filters`)** | `SET LOCAL hnsw.ef_search` + `hnsw.iterative_scan = relaxed_order` | `$vectorSearch.filter`（index 預先宣告 filter 欄位） | `knn.filter`（Lucene pre-filter） |
| **多分片策略** | `ShardedAdapter` 包裝 $S$ 個 `PostgresAdapter` | `ShardedAdapter` 包裝 $S$ 個 `MongoDBAdapter`（每 Pod 含 `mongod+mongot`） | 原生 `number_of_shards: S` + `routing` 參數 |
| **維護作業 (`run_maintenance`)** | `VACUUM ANALYZE` | `compact` | `_forcemerge(max_num_segments=1)` |

---

## 4. `ResourceMonitor` 監控與分片偏斜計算原理

1. 每個實驗階段透過 `with monitor.track("<phase_name>") as summary:` 包覆，自動啟動背景 daemon 執行緒每秒採集一次樣本。
2. **三種正式採集後端**：
   - `docker`：`docker stats --no-stream --format '{{json .}}'`
   - `k8s`：`kubectl top pods -n <ns> -l <selector> --containers --no-headers`（需叢集開啟 `metrics-server`，且 `vec-eval-runner` Helm Chart 已內建 RBAC）
   - `prometheus`：透過 HTTP API 查詢 `container_cpu_usage_seconds_total` 與 `container_memory_working_set_bytes`
3. **Pod 層級彙整與偏斜係數**：
   - 在 K8s 多容器 Pod（如 `vec-eval-mongodb-0/mongod` 與 `vec-eval-mongodb-0/mongot`）中，監控器會先依 Pod 名稱加總該分片的實際總 CPU 與總 RAM，再跨所有分片 Pod 計算：
     $$\text{shard\_cpu\_skew} = \frac{\max_i(\text{CPU\_peak}_i)}{\text{mean}_i(\text{CPU\_peak}_i)}, \qquad \text{shard\_mem\_skew} = \frac{\max_i(\text{MEM\_peak}_i)}{\text{mean}_i(\text{MEM\_peak}_i)}$$
   - 原始每秒樣本另存於 `results/<run_id>/resources/<phase>.jsonl`，方便事後繪製任意時間區段的 CPU/Memory 曲線。

---

## 5. 設定檔對照表（`configs/`）

| 設定檔 | 適用情境 | 資料來源 | 監控模式 | 分片數 |
| :--- | :--- | :--- | :--- | ---: |
| `configs/dataset_public.yaml` | Track 1 公開中英 1024d 準備 | HF `CohereLabs/wikipedia-2023-11-embed-multilingual-v3` | — | — |
| `configs/dataset_prod.yaml` | Track 2 兩欄 CSV 轉換與 10K→1M 擴增 | `data/raw/prod_10k.csv` (`chunk_content`, `chunk_embedding`) | — | — |
| `configs/benchmark_10k.yaml` | 本地 Docker 試跑（Production 10K） | `data/processed/track2_prod/docs_10k.parquet` | `docker` | 1 |
| `configs/benchmark_public_10k.yaml` | 本地 Docker 試跑（Public 10K） | `data/processed/track1_public/docs_10k.parquet` | `docker` | 1 |
| `configs/benchmark_1m.yaml` | K8s 單節點正式壓測（Production 1M） | `data/processed/track2_prod/docs_1m.parquet` | `k8s` | 1 |
| `configs/benchmark_public_1m.yaml` | K8s 單節點正式壓測（Public 1M） | `data/processed/track1_public/docs_1m.parquet` | `k8s` | 1 |
| `configs/benchmark_sharded_4x.yaml` | K8s 4-Shard 分片擴展與熱點壓測 | `data/processed/track2_prod/docs_1m.parquet`（可替換更大語料） | `k8s` | 4 |
