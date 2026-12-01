# 實驗操作手冊與數據判讀指南（Runbook）

本手冊說明如何從零開始依序執行 **Phase 1（單節點基準 `4 CPU / 16 GiB`）** 到 **Phase 2（大規模水平分片 Sharding `S = 1 → 2 → 4`）** 的所有實驗，並逐一對照每個階段會產出哪些檔案、**該觀察哪些關鍵數據與異常紅旗（Red Flags）**。

> 所有指令皆使用標準 `python3 -m venv` + `pip`，**不需要 `uv`**。

---

## 實驗執行總覽

```text
Stage 0：環境安裝與監控前置檢查（Docker / K8s Metrics Server）
   ↓
Stage 1：資料集準備（Track 1 公開 1024d & Track 2 脫敏 CSV 10K→1M）＋ 品質檢核
   ↓
Stage 2：Phase 1 本地 Docker Compose 10K 全流程試跑（驗證管線與監控）
   ↓
Stage 3：Phase 1 Kubernetes 1M 單節點正式評測（A1–A3 / B1–B4 / B5 量化）
   ↓
Stage 4：Phase 2 Kubernetes 多分片 Sharding 評測（S1–S5：擴展效率、路由與熱點偏斜）
   ↓
Stage 5：報表彙整、圖表判讀與最終選型決策
```

---

## Stage 0：環境準備與前置檢查

### 0.1 安裝 Python 虛擬環境

```bash
# 需要 Python 3.11 ~ 3.13
make setup          # 或手動：python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install --no-deps -e .
source .venv/bin/activate

# 若要加速 1M Exact KNN Ground Truth 計算（強烈建議於正式壓測機安裝 FAISS）
pip install -r requirements-ml.txt
```

### 0.2 確認 CPU / Memory 監控來源可用

- **本地 Docker 模式**：確認 `docker stats --no-stream` 能正常輸出容器 CPU 與記憶體。
- **Kubernetes 模式**：確認叢集已安裝 `metrics-server`（否則 K8s CPU/Memory 監控會回傳空值）：
  ```bash
  kubectl top nodes
  ```
  > 若叢集改用 Prometheus / cAdvisor，可在 YAML 的 `monitor.mode` 改為 `"prometheus"` 並填入 `monitor.prometheus_url`。

---

## Stage 1：準備雙軌資料集與 Ground Truth

### 1.1 Track 1：網路公開中英 1024d 資料集（免 GPU）

```bash
# 10K 試跑版（約數十秒完成，會自動產出 docs_10k / queries_10k / ground_truth_10k）
vec-eval prepare-public --config configs/dataset_public.yaml --total-docs 10000

# 1M 正式壓測版（串流寫入 Parquet，免 GPU）
vec-eval prepare-public --config configs/dataset_public.yaml --total-docs 1000000
```

### 1.2 Track 2：Production 2 欄 CSV（`chunk_content, chunk_embedding`）→ 10K + 1M

```bash
# 1. 將脫敏 CSV 放至 data/raw/prod_10k.csv 並執行 10K 標準化 + 1M 科學擴增
vec-eval augment-prod --config configs/dataset_prod.yaml --csv-path data/raw/prod_10k.csv

# 2. 產生 Exact KNN Ground Truth（含無過濾 + 四段過濾）
vec-eval build-gt \
  --docs data/processed/track2_prod/docs_10k.parquet \
  --queries data/processed/track2_prod/queries_10k.parquet \
  --output data/processed/track2_prod/ground_truth_10k.parquet

vec-eval build-gt \
  --docs data/processed/track2_prod/docs_1m.parquet \
  --queries data/processed/track2_prod/queries_1m.parquet \
  --output data/processed/track2_prod/ground_truth_1m.parquet
```

### 🔎 Stage 1 應該觀察哪些數據？

1. **檢視 `data/processed/track2_prod/augmentation_report.json`**（驗證擴增是否失真）：
   - `augmented_geometry.exact_duplicate_rate`：**必須接近 `0.0`**（確保沒有重複向量讓 HNSW 失效）。
   - `base_geometry.nn1_cosine_p50 / p90` vs. `augmented_geometry.nn1_cosine_p50 / p90`：兩者應接近，代表擴增向量保留了真實資料的叢集密度。
   - `base_geometry.pca_top10_cum_var` vs. `augmented_geometry.pca_top10_cum_var`：確認內在維度（向量分佈各向異性）沒有被雜訊破壞。
   - `base_text_len_quantiles` vs. `augmented_text_len_quantiles`：確認擴增文本長度分佈貼近真實文件。
2. **檢視 `build-gt` 輸出的 `selectivity_actual`**：
   - 確認四段過濾的實際命占比落在目標附近：`filter_50` (~0.50)、`filter_10` (~0.10)、`filter_1` (~0.01)、`filter_0_1` (~0.001)。

---

## Stage 2：Phase 1 本地 Docker Compose 10K 全流程試跑

> **公平鐵律**：每次只啟動**單一待測資料庫**，跑完就 `down -v` 釋放資源再換下一家。

### 2.1 依序執行三家 DB（以公開 10K 為例；若跑 Production 10K 改用 `configs/benchmark_10k.yaml`）

```bash
# --- 1. PostgreSQL ---
docker compose -f infra/docker-compose/docker-compose.postgres.yml up -d
vec-eval run --config configs/benchmark_public_10k.yaml --db postgres
docker compose -f infra/docker-compose/docker-compose.postgres.yml down -v

# --- 2. MongoDB (mongod + mongot) ---
docker compose -f infra/docker-compose/docker-compose.mongodb.yml up -d
# 等待 mongot health (http://127.0.0.1:8080/health) 就緒後執行
vec-eval run --config configs/benchmark_public_10k.yaml --db mongodb
docker compose -f infra/docker-compose/docker-compose.mongodb.yml down -v

# --- 3. Elasticsearch ---
docker compose -f infra/docker-compose/docker-compose.elasticsearch.yml up -d
vec-eval run --config configs/benchmark_public_10k.yaml --db elasticsearch
docker compose -f infra/docker-compose/docker-compose.elasticsearch.yml down -v

# --- 產出 Phase 1 試跑報表 ---
vec-eval report --results-dir results --output-dir reports/phase1_10k
```

### 🔎 Stage 2 應該觀察哪些數據？

- **端到端正確性**：確認三家在 B1 高 `effort` 下都能達到 **Recall@10 ≥ 0.95**，代表距離度量（cosine）與 Ground Truth 對齊無誤。
- **資源監控是否有值**：檢查 `results/<run_id>/resources/*.jsonl` 是否有每秒紀錄，且 MongoDB 的 `per_container_peak` 同時列出 `vec-eval-mongod` 與 `vec-eval-mongot`。
- **中英原文 FTS 先期現象**：觀察 B2 報表中 `en`、`zh`、`mixed` 三層的 `hit_rate`（可提前看到 PG 原生 `tsvector('simple')` 在無空白中文原文上的召回特性）。

---

## Stage 3：Phase 1 Kubernetes 1M 單節點正式評測（`4 CPU / 16 GiB`）

### 3.1 建置 Runner 映像並準備 K8s 環境

```bash
docker build -t <your-registry>/vec-eval-runner:latest .
docker push <your-registry>/vec-eval-runner:latest

kubectl create namespace vec-eval
```

> 將 Stage 1 產出的 1M Parquet 檔（`docs_1m.parquet`、`queries_1m.parquet`、`ground_truth_1m.parquet`）放入 `vec-eval-runner` 掛載的 PVC（`/app/data/processed/...`）。

### 3.2 逐一部署單節點 DB（`shardCount=1`）並執行壓測

以 PostgreSQL 為例（MongoDB 與 Elasticsearch 替換對應 Chart 與 `--db` 參數即可；每家測完請 `helm uninstall` 清出乾淨節點）：

```bash
# 1. 部署 PostgreSQL (Guaranteed QoS: 4 CPU / 16 GiB)
helm upgrade --install vec-pg infra/charts/vec-eval-postgres -n vec-eval --set shardCount=1
kubectl rollout status statefulset/vec-eval-postgres -n vec-eval

# 2. 執行標準 FP32 完整評測（A1 Mode 1 Load-then-Index + A2 + A3 + B1–B4；若需測 A4 異動退化請於 phases 加上 a4）
helm upgrade --install vec-runner infra/charts/vec-eval-runner -n vec-eval \
  --set image.repository=<your-registry>/vec-eval-runner \
  --set image.tag=latest \
  --set 'args={run,--config,/app/configs/benchmark_1m.yaml,--db,postgres,--phases,a1\,a2\,a3\,b1\,b2\,b3\,b4\,a4,--quantization,fp32,--ingest-mode,load_then_index}'

# 3. （選做對照）A1 Mode 2：邊建索引邊寫入
#    args: run --config /app/configs/benchmark_1m.yaml --db postgres --phases a1 --ingest-mode index_while_loading

# 4. B5 量化壓縮對照（針對 16 GiB 記憶體瓶頸特別關鍵）
#    - PostgreSQL: --quantization fp16  以及 --quantization binary
#    - Elasticsearch: --quantization int8 以及 --quantization binary
#    - MongoDB: --quantization int8（對應 scalar）以及 --quantization binary

# 5. 測完卸載並清理 PVC，再換下一家 DB
helm uninstall vec-pg -n vec-eval
```

### 🔎 Stage 3（Phase 1 1M 正式壓測）各實驗該看哪些數據與判讀重點？

所有明細都記錄在 `results/<run_id>/summary.json`，彙整表格與圖表在 `reports/comparison_report.md`。

| 實驗階段 | 關鍵 JSON 欄位 / 報表指標 | 重點判讀與異常紅旗（Red Flags） |
| :--- | :--- | :--- |
| **A1 全量寫入與建索引** | • `write_docs_per_sec`、`write_sec`<br>• `index_timings_sec`（`fts_index_sec` / `ann_index_sec`）<br>• `storage.total_gib`<br>• `resources_write` / `resources_index`：`cpu_cores_max`、`mem_gib_max`、`mem_pct_of_limit_max` | • 比較 **Load-then-Index vs. Index-while-Loading** 的總耗時差距。<br>• **紅旗**：若 `mem_pct_of_limit_max > 90%` 或 Pod 發生 `OOMKilled`，代表 1M fp32 已觸及 16 GiB 天花板，務必對照 B5 量化結果。<br>• 針對 MongoDB，看 `per_container_peak` 確認瓶頸在 `mongod` 還是 `mongot`。 |
| **A2 增量寫入／更新／刪除** | • `batch_size_1 / 50 / 500` 的 `ops_per_sec`<br>• `batch_latency.p50_ms / p95_ms / p99_ms`<br>• `resources.cpu_cores_avg / max` | • 觀察單筆即時寫入（`bs=1`）與小批次（`bs=50`）的吞吐差距。<br>• 確認在 1M 索引已存在時，Update/Delete 是否造成延遲急遽惡化。 |
| **A3 秒級可見延遲（Freshness）** | • `bg_rate_0 / 50 / 200 / 500` 各自對應的：<br>  - `fts_visibility_ms.p50_ms / p95_ms`<br>  - `ann_visibility_ms.p50_ms / p95_ms`<br>  - `fts_timeout_count`、`ann_timeout_count` | • **核心 SLA 檢驗**：在目標背景寫入速率下，p95 是否守在 **≤ 1,000–2,000 ms**？<br>• **紅旗**：若背景寫入升到 `200/500 docs/s` 時，ES 或 `mongot` 的可見延遲線性飆升甚至出現 timeout，代表索引同步速度跟不上寫入速度。 |
| **A4 大量異動後退化（Post-Churn）** | • `storage_before_churn` / `storage_after_churn` / `storage_after_maintenance`<br>• `ann_latency_before_maintenance` vs. `after_maintenance`<br>• `maintenance_timings_sec` | • **注意**：A4 會刻意刪除／更新 `churn_ratio`（預設 10%）語料，系統會自動排在所有檢索測試後執行。<br>• 觀察 `VACUUM ANALYZE` / `_forcemerge` / `compact` 耗時與空間回收效益。 |
| **B1 純 ANN Pareto** | • `recall_at_k`（K=10, 50）<br>• `latency.p50_ms / p95_ms / p99_ms`、`qps`<br>• `charts/ann_pareto.png` | • **公平比較法**：在 Pareto 圖上畫一條 `Recall@10 = 0.95` 垂直線，比較三家達標時的 **p95 延遲、QPS 與 RAM 用量**。<br>• 同時看 `K=50`（未來應用層做 RRF 融合時的候選集成本）。 |
| **B2 純 FTS / BM25（原文分層）** | • `en` / `zh` / `mixed` 各層的：<br>  - `hit_rate`、`avg_hits_returned`<br>  - `latency.p50_ms / p95_ms`、`qps` | • 比較三家「直接吃中英原文」的能力。<br>• **紅旗**：若某引擎 `en` 命中率高但 `zh` 命中率極低（例如 PG 原生 `tsvector('simple')` 對無空白中文句），這就是選型時必須正視的原生能力落差。 |
| **B3 Metadata Filter（50% → 0.1%）** | • `filter_50 / 10 / 1 / 0_1` 的：<br>  - `recall_at_k`、`underfill_rate`<br>  - `latency.p95_ms`、`qps`<br>• `charts/filtered_selectivity.png` | • **最容易分出高下的測試**：觀察過濾嚴格到 `1% / 0.1%` 時：<br>  1. `recall_at_k` 是否斷崖下跌？<br>  2. `underfill_rate` 是否 > 0（代表 post-filter 掃完候選仍湊不滿 10 筆）？<br>  3. `p95_ms` 是否比無過濾慢上數倍？ |
| **B4 高併發請求回應壓測（Closed-Loop + Open-Loop + Mixed）** | • **Closed-Loop（`c=1..128` 持續壓測）**：`ann_concurrency`、`fts_concurrency`、`ann_filtered_concurrency` 的 `qps`、`p50/p95/p99_ms`、`error_rate`、`sla_pass_rate`（`<50/100/200ms`）<br>• **Open-Loop（目標 QPS 到達率）**：`target_qps` vs. `achieved_qps`、`e2e_latency.p95/p99_ms` vs. `service_latency.p95_ms`、`dropped_overload_count`<br>• **Mixed Workload**：邊寫邊讀下的前景 `p99_ms`<br>• 圖表：`charts/concurrency_response.png` | • **看拐點（Knee Point）**：在 `concurrency_response.png` 中找出「QPS 停止成長但 p95/p99 開始垂直飆升」的併發數，即該 DB 在 `4C/16G` 下的最大安全併發。<br>• **看 Coordinated Omission**：在 Open-Loop 報表中，一旦 `e2e_latency.p95` 明顯大於 `service_latency.p95` 或 `achieved_qps < target_qps`，代表請求已開始在佇列排隊堆積。<br>• **紅旗**：任何併發階梯出現 `error_rate > 0%`、或 `SLA <100ms` 跌破 95%，即超過線上可接受承載上限。 |
| **B5 量化壓縮（FP32 vs. FP16 / Int8 / Binary）** | • 不同 `--quantization` 下的：<br>  - `mem_gib_max` 節省比例<br>  - `recall_at_k` 掉幅<br>  - `p95_ms` 與 `index_timings_sec` 改善幅度 | • 評估在 16 GiB 單機預算下，哪個量化等級能在 **Recall@10 損失 < 1–2%** 的前提下大幅降低 RAM 壓力並提升 QPS。 |

---

## Stage 4：Phase 2 Kubernetes 大規模 Sharding 評測（`S = 1 → 2 → 4`）

當資料量超過單機 16 GiB 甜蜜點（例如 3M–4M+ 筆）或需要更高吞吐時，執行本階段測試。

### 4.1 執行 Strong Scaling（S1）與 Weak Scaling（S2）

- **S1（強擴展性）**：固定同一份資料集（如 `docs_1m.parquet` 或 `docs_3m.parquet`），分別在 `shardCount=1`、`2`、`4` 下執行壓測。
- **S2（弱擴展性）**：維持每分片 1M 筆（`1M @ shardCount=1`、`2M @ shardCount=2`、`4M @ shardCount=4`），觀察延遲是否維持平坦。

### 4.2 執行 4-Shard 路由策略對比（S3）與跨分片一致性（S5）

```bash
# 1. 部署 4-Shard 叢集（每分片 4 CPU / 16 GiB，總計 16 CPU / 64 GiB，自動分散不同 Node）
helm upgrade --install vec-pg infra/charts/vec-eval-postgres -n vec-eval --set shardCount=4
# （MongoDB 與 Elasticsearch 同理：--set shardCount=4）

# 2. 測試策略 A：Hash(doc_id) 均勻分片 + 全分片 Scatter-Gather
vec-eval run \
  --config configs/benchmark_sharded_4x.yaml \
  --db postgres \
  --routing doc_id \
  --phases a1,a3,b1,b2,b3,b4,s3,s5

# 3. 測試策略 B：Hash(tenant_id) 租戶定向路由（Targeted Routing）+ 熱點爆量測試
vec-eval run \
  --config configs/benchmark_sharded_4x.yaml \
  --db postgres \
  --routing tenant_id \
  --phases a1,a3,b1,b2,b3,b4,s3,s5

# 4. 彙整單節點（S=1）與多分片（S=2, 4）結果產出分片專題報表
vec-eval report-sharded --results-dir results --output-dir reports/phase2_sharding
```

### 🔎 Stage 4（Sharding）應該觀察哪些數據？

檢視 `reports/phase2_sharding/sharding_report.md` 與兩張圖表（`sharding_scaling.png`、`sharding_skew.png`）：

1. **寫入與查詢擴展效率（S1 / S2）**：
   - `Ingest Speedup`（$\text{docs/s}(4) / \text{docs/s}(1)$）：理想接近 `3.2x–3.8x`。
   - `Scaling Eff.`（$\frac{\text{QPS}(S)}{S \times \text{QPS}(1)}$）：Scatter-Gather 模式通常為 `0.60–0.85`；Targeted Routing 應可接近 `0.90+`。
   - **Straggler 尾延遲放大**：比較 `S=1` vs. `S=4` 的 `p99_ms / p50_ms` 比值，看多節點協調是否拉長尾延遲。
2. **路由策略權衡與熱點偏斜（S3 — `sharding_skew.png`）**：
   - 比較 `doc_id` vs. `tenant_id` 在 `B3 (filter_1 / filter_0_1)` 與 `S3` 下的：
     - **`ann_hot_tenant.p95_ms` vs. `ann_normal.p95_ms`**：`tenant_id` 路由在低併發時單分片極快，但在熱點租戶爆量時是否反過來拖慢該分片？
     - **`doc_skew_max_over_mean`**：資料量最重分片 / 平均分片（理想 = `1.0`；若 > `1.5` 表示租戶資料偏斜明顯）。
     - **`shard_cpu_skew_max_over_mean` / `shard_mem_skew_max_over_mean`**：由 `ResourceMonitor` 從 K8s 所有分片 Pod 即時算出（MongoDB 已自動合併每 Pod 內 `mongod + mongot`）。**紅旗**：若 `cpu_skew > 1.8` 且單分片觸頂 `4.0 cores`，代表 `Hash(tenant_id)` 在你們的偏斜分佈下會產生熱點瓶頸，應改採 `doc_id` 分片或對超大租戶做拆桶（salting）。
3. **跨分片秒級可見性（S4 — 多分片 A3）**：
   - 比較 `S=4` 高背景寫入（`500 / 1000 docs/s`）下的 `fts_visibility_ms.p95_ms` 與 `ann_visibility_ms.p95_ms`，確認多節點同步不會造成可見性退化。
4. **跨分片檢索品質一致性（S5）**：
   - `ann_oversampling_sweep`（`1.0x / 1.5x / 2.0x`）：確認跨分片合併時需不需要將每分片取回量放大至 `1.5x` 才能維持 `Recall@10 ≥ 0.95`，以及額外的網路與延遲成本。
   - `es_bm25_idf_drift.top10_overlap_qtf_vs_dfs`（Elasticsearch 專用）：若 `query_then_fetch` 與 `dfs_query_then_fetch` 重疊率偏低（例 < 0.85），代表跨分片本地 IDF 漂移明顯，需評估開啟 DFS 的延遲代價。

---

## Stage 5：產出檔案總覽與選型決策矩陣

### 5.1 所有產出檔案地圖

```text
results/<run_name>_<db>_s<S>_<routing>_<quant>_<timestamp>/
├── summary.json                  # 該次執行所有階段（A1-A3, B1-B4, S3, S5）的完整統計與 CPU/RAM 彙整
└── resources/
    ├── A1_bulk_write_*.jsonl     # 每 1 秒採集的原始 CPU cores / Memory GiB / 每容器明細
    ├── A1_index_build_*.jsonl
    ├── A3_freshness_*.jsonl
    ├── B1_ann_*.jsonl
    └── S3_hot_tenant_*.jsonl

reports/
├── comparison_report.md          # Phase 1 跨 DB 總對比表（含 Latency / Recall / Freshness / CPU & RAM）
├── sharding_report.md            # Phase 2 擴展效率與熱點偏斜總表
└── charts/
    ├── ann_pareto.png            # Recall@10 vs p95 Latency Pareto 曲線
    ├── filtered_selectivity.png  # 50% -> 0.1% 過濾 Recall 與延遲曲線
    ├── concurrency_response.png  # Concurrent Requests vs QPS 與 p95/p99 拐點曲線
    ├── resource_peaks.png        # 跨 DB 峰值 CPU / Memory 對比（含 4C/16G 紅線）
    ├── sharding_scaling.png      # S=1/2/4 寫入加速、延遲與 QPS 擴展曲線
    └── sharding_skew.png         # Doc / CPU / Memory 熱點分片偏斜對比圖
```

### 5.2 最終選型判讀參考

| 如果你的實驗數據呈現以下特徵 | 建議選型傾向與後續行動 |
| :--- | :--- |
| **秒級 Freshness（≤ 1s）為硬性 SLA**、且需要與既有業務資料做強一致交易／Join、且 FTS 以英文／精準詞為主（或願意搭配外掛分詞） | 優先考慮 **PostgreSQL (`pgvector`)**（並評估 `halfvec` 降低 16 GiB 記憶體壓力；若超過單機容量需負擔應用層 Sharding 開發成本）。 |
| **中英原文 BM25 命中率與相關性要求高**、高度依賴複雜 **Metadata Filter（1% / 0.1%）**、且未來確定需平滑水平擴展至多節點 | 優先考慮 **Elasticsearch**（原生多分片 + 原生 `cjk` BM25 + Pre-filter HNSW + `int8_hnsw`/`bbq_hnsw` 量化；留意 `refresh_interval=1s` 在高寫入下的 CPU 與合併開銷）。 |
| 現有系統已重度採用 **MongoDB 文件模型**、想在同一生態系中獲得 Lucene BM25 + HNSW | 評估 **MongoDB (`mongod` + `mongot`)**，重點盯緊 **A3 高寫入下的 `mongot` 同步延遲**、**`mongod/mongot` 記憶體切分比** 與多節點運維成本。 |

---

## Stage 6：常見問題排解（Troubleshooting）

| 現象 / 錯誤 | 原因 | 解法 |
| :--- | :--- | :--- |
| **K8s 報表中的 CPU / Memory 顯示 `N/A`** | 叢集未安裝 `metrics-server`，或 Runner 缺少 `metrics.k8s.io` 讀取權限 | 先確認 `kubectl top pods -n vec-eval --containers` 有數據；使用 `vec-eval-runner` Helm Chart（已內建 RBAC），或將 `monitor.mode` 改為 `prometheus` 並設定 `prometheus_url`。 |
| **Elasticsearch Pod 啟動失敗（`max virtual memory areas vm.max_map_count [65530] is too low`）** | K8s 節點未設定 `vm.max_map_count=262144`，或叢集禁止 privileged initContainer | 預設 Helm Chart 會以 initContainer 自動調整；若叢集禁止特權容器，請由維運在 Node 預先設定 `sysctl -w vm.max_map_count=262144` 後再以 `--set sysctlInitContainer.enabled=false` 部署。 |
| **MongoDB 啟動後 `$vectorSearch` 報錯或建索引逾時** | `mongot` 尚未完成與 `mongod` Replica Set 的初次連線，或 `rs0` 尚未初始化 | 確認 `mongo-rs-init` Job 已 `Completed`，且 `mongot` health 端點（`:8080/health`）回傳 `200 OK` 後再啟動壓測。 |
| **1M `fp32` 建索引或查詢期間 Pod 發生 `OOMKilled`（16 GiB 上限）** | 1M × 1024d `fp32` + HNSW + FTS 貼近 16 GiB 邊界 | 這是重要的實測結論！記錄 OOM 發生階段後，改用 **B5 量化參數**（PG `--quantization fp16`、ES/Mongo `--quantization int8`）重測，或進入 **Phase 2 Sharding**（`shardCount=2` / `4`）。 |
| **PostgreSQL 在 B2 的 `zh` 中文原文 `hit_rate` 明顯偏低** | PG 原生 `to_tsvector('simple', text)` 僅依空白與標點切詞，對無空白連續中文字不會自動斷詞 | 屬於「直接吃原文＋PG 原生 FTS」的真實引擎特性，請如實記錄於選型比較表，作為是否需外掛分詞器或選用 ES / `mongot` 的量化依據。 |

