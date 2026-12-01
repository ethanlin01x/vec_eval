# Vector & Full-Text DB 評估實驗設計（PostgreSQL vs. MongoDB vs. Elasticsearch）

> **版本**：v3（已定案）  
> **目標**：以 **100% 開源免費自架方案**（Docker Compose + Kubernetes Helm Charts），在統一 **`4 vCPU / 16 GiB RAM`** 資源上限與 **100 萬筆以上、1024 維向量、中英混合原文** 規模下，公平評估 **PostgreSQL**、**MongoDB (`mongot`)** 與 **Elasticsearch** 在 **ANN（向量檢索）** 與 **Full-Text Search / BM25（全文檢索）** 上的 **Ingestion**、**Retrieval**、**秒級即時可見性** 與 **Metadata Filter** 能力。

---

## 1. 定案規格總覽（Finalized Spec）

| 項目 | 定案內容 |
| :--- | :--- |
| **受測資料庫** | PostgreSQL 17 (`pgvector` 0.8+)、MongoDB Community 8.x (`mongod` + `mongot`)、Elasticsearch 8.x/9.x（皆為 100% 開源／免費版本） |
| **單一 DB 資源上限** | **`4 vCPU / 16 GiB RAM`**（K8s `requests == limits` Guaranteed QoS；MongoDB 為 `mongod + mongot` 兩者總和） |
| **核心評估項目** | 1. **ANN**：Ingestion + Retrieval + Metadata Filter + 秒級 Freshness + Quantization<br>2. **Full-Text Search / BM25**：Ingestion + Retrieval + Metadata Filter + 秒級 Freshness |
| **Hybrid / RRF** | **Phase 1 不比較**（未來於應用層自行實作 RRF，列為 Phase 2 選配） |
| **語系與文本輸入** | **中英混合原文直接寫入**，不另外評測比較 Tokenizer（各引擎使用原生預設／內建標準設定） |
| **PG 全文檢索方案** | **原生 `tsvector` + GIN 索引（`ts_rank_cd`）** |
| **部署方式** | **Docker Compose**（本地開發／10K 驗證）+ **Kubernetes Helm Charts**（正式 1M+ 壓測） |
| **資料集雙軌制** | **Track 1**：公開中英資料集（1M 筆 × 1024d）<br>**Track 2**：現有 Production 脫敏 **CSV（10K 筆，已含 1024d embedding）** → 原始 10K 基準 + 科學擴增至 1M 筆 |
| **關鍵 SLA 重點** | **秒級即時可搜（≤ 1–2s Freshness）**、**Metadata Filter 過濾檢索** |

---

## 2. 受測系統配置與 16 GiB 資源公平切分

### 2.1 三家引擎技術對照（直接吃原文）

| 能力 | PostgreSQL | MongoDB (`mongot`) | Elasticsearch |
| :--- | :--- | :--- | :--- |
| **映像檔** | `pgvector/pgvector:pg17` | `mongo:8` (Replica Set) + `mongodb/mongodb-community-search` (`mongot`) | `docker.elastic.co/elasticsearch/elasticsearch:8.x`（Basic 免費版） |
| **ANN 索引** | `pgvector` HNSW（`vector(1024)` / 量化對照 `halfvec(1024)`、`bit(1024)`） | `$vectorSearch`（Lucene HNSW via `mongot`，量化對照 `scalar` / `binary`） | `dense_vector`（`hnsw` / 量化對照 `int8_hnsw`、`bbq_hnsw`） |
| **全文檢索（吃原文）** | 原生 `tsvector` (`simple` config) + GIN 索引 + `ts_rank_cd` | `$search`（Lucene BM25，`lucene.cjk` analyzer） | 原生 Inverted Index（Lucene BM25，`cjk` analyzer） |
| **Metadata Filter** | B-Tree 索引 + `pgvector` `hnsw.iterative_scan` | Vector/Search Index 內宣告 `filter` 欄位（pre-filter） | `knn.filter` / `bool.filter`（Lucene pre-filter） |
| **距離度量** | Cosine (`<=>`) 或 Inner Product (`<#>`) | `cosine` / `dotProduct` | `cosine` / `dot_product` |
| **即時可見機制** | Commit 後即時可見（強一致） | `mongod` → `mongot` 非同步同步 | Near Real-Time，受 `refresh_interval` 控制（預設 1s） |

> [!WARNING]
> **直接吃中英原文的引擎特性觀察點（本實驗需如實記錄）**：
> - Elasticsearch（`cjk`）與 MongoDB `mongot`（`lucene.cjk`）原生即可對連續中文字進行 bigram 切分並保留英文詞彙。
> - PostgreSQL 原生 `to_tsvector('simple', text)` 僅依空白與標點切詞，**對無空白的連續中文句子不會自動斷詞**。在「直接吃原文」的條件下，我們會同時記錄 **英文詞查詢** 與 **中文詞查詢** 的召回差異，將此原生能力限制如實反映在最終選型評估報告中。

### 2.2 `4 vCPU / 16 GiB RAM` 資源配置與記憶體切分

1M 筆 × 1024 維 `float32` 原始向量約 **4.1 GB**；加上 HNSW 圖結構（~6–9 GB）、FTS 倒排索引、原始文件與執行期記憶體，**16 GiB 正好位於 1M 規模的記憶體壓力甜蜜點**。因此三家皆需合理的記憶體分配，避免 JVM Heap 設太大反而擠壓 Lucene off-heap Page Cache：

| DB 引擎 | Pod / Container 資源配額 | 建議記憶體參數配置 |
| :--- | :--- | :--- |
| **PostgreSQL** | 單一 Container：<br>`4 vCPU / 16 GiB RAM` | `shared_buffers = 4GB`<br>`effective_cache_size = 12GB`<br>`maintenance_work_mem = 4GB`（建索引期）<br>`work_mem = 64MB`<br>剩餘 ~10–11 GiB 給 OS Page Cache 緩存 HNSW / GIN |
| **Elasticsearch** | 單一 Container：<br>`4 vCPU / 16 GiB RAM` | `ES_JAVA_OPTS="-Xms6g -Xmx6g"`（JVM Heap 6 GiB）<br>剩餘 ~10 GiB 給 OS Page Cache 存放 Lucene off-heap HNSW 與倒排索引 |
| **MongoDB (`mongot`)** | 同 Pod（或同預算）兩容器合計 `4 vCPU / 16 GiB`：<br>• `mongod`: `1.5 vCPU / 4 GiB`<br>• `mongot`: `2.5 vCPU / 12 GiB` | `mongod`: `wiredTigerCacheSizeGB = 2`<br>`mongot`: JVM Heap `4g` + 剩餘 ~8 GiB off-heap Page Cache 給 Lucene HNSW / BM25<br>（必要時可測試 `1/3` vs `1.5/2.5` CPU 拆分配比） |

> [!IMPORTANT]
> **K8s 隔離原則**：
> - 所有 DB Helm Chart 強制設定 `requests == limits`（Guaranteed QoS），PVC 使用相同的 `StorageClass`（建議同規格 SSD/NVMe，容量預設 `100 GiB`）。
> - **Benchmark Runner Job** 透過 `podAntiAffinity` / `nodeSelector` 排程至不同 Node，避免壓測程式搶佔 DB 資源。
> - 壓測時每次僅對單一 DB 執行工作負載，避免共用底層磁碟或網路 I/O 互相干擾。

---

## 3. 雙軌測試資料集設計

### 3.1 統一內部格式（Standardized Parquet）

不論 Track 1 或 Track 2，前處理腳本皆先轉成統一的標準 Parquet 檔案（供三個 Adapter 直接讀取），確保寫入速度測試不受 CSV 字串解析速度干擾：

```text
Standardized Columns:
- doc_id        : string (unique)
- text          : string (中英混合原文，參與 FTS/BM25；可由 title + body 組合或分欄)
- embedding     : fixed_size_list<float32>[1024] (已檢查維度與 L2 norm)
- meta_*        : 依 Production CSV 實際欄位保留 Metadata（例如 tenant_id, category, tags, created_at）
```

### 3.2 Track 1：公開中英資料集（1M 筆 × 1024d）

- **目的**：在真實大規模自然語言分佈下，評估三家的吞吐、記憶體壓力，並透過公開標註集（qrels）量測真實 **ANN Recall@10** 與 **FTS/BM25 NDCG@10**。
- **資料構成**：
  - 語料：`zhwiki` + `enwiki` 段落切塊（依中英混合比例組合，共 **1,000,000 筆**，另切 **100K** 作為 Tier 1 快速調參子集）。
  - 品質子集：混入 **MIRACL (`zh` + `en`)** 帶相關性標註（qrels）的文件與查詢，用於計算 FTS/BM25 的 **NDCG@10 / MRR@10**。
  - 1024d Embedding：離線統一以開源多語模型 **`BAAI/bge-m3`（1024 維）** 批次產生並儲存（評測時零推論開銷）。
  - 合成 Metadata：比照 Production 常見型態產生 `tenant_id`（Zipf 偏斜）、`category`（20 類）、`created_at`（1 年期），供四段 Selectivity 過濾測試。

### 3.3 Track 2：Production 脫敏 CSV（10K 原始 → 1M 科學擴增）

- **輸入**：現有脫敏 CSV 檔案（10,000 筆），僅包含兩個欄位：
  - `chunk_content`：中英混合原文內容
  - `chunk_embedding`：1024 維向量
- **自動補齊欄位**：前處理與擴增管線（`data/augment_prod.py`）會自動產生唯一 `doc_id`，並以固定亂數種子合成標準化的 Metadata 過濾欄位（`status` 50%、`category` 20 類、`tenant_id` 1000 租戶含 Zipf 偏斜、`created_at` 一年時間區間），確保 Track 2 同樣能完整執行 B3 四段 Selectivity 過濾測試。
- **欄位映射設定（`configs/dataset_prod.yaml`）**：預設對應 `chunk_content` 與 `chunk_embedding`，並支援彈性調整。
- **兩個規模**：
  - **Track 2a（10K 原始真實資料）**：直接匯入驗證 Schema、語法、功能正確性與小規模基準（可在本地 Docker Compose 跑完）。
  - **Track 2b（10K → 1M 科學擴增，100x）**：保留原始 10K 真實資料不動，額外擴增 990K 筆組成 1,000,000 筆正式語料庫。

> [!CAUTION]
> **嚴禁直接複製 100 次**：直接複製會產生 100 筆距離為 `0.0` 的完全相同向量與文字，導致 HNSW 圖退化、Recall@10 因 100 筆同分平手而失真，FTS 詞頻分佈也會失準。

- **10K → 1M 科學擴增管線（`data/augment_prod.py`）**：
  1. **1024d 向量擴增（k-NN Mixup + 校準雜訊）**：
     - 先在 10K 真實向量中找出每筆的 $k=10$ 近鄰，隨機取鄰近配對進行插值 $\mathbf{v}' = \alpha \mathbf{v}_i + (1-\alpha)\mathbf{v}_j + \epsilon$（$\alpha \in [0.15, 0.85]$），加上微小高斯雜訊 $\epsilon$ 後重新 L2 正規化。
     - **自動品質檢查**：產出擴增檢核報告，比對擴增前後的「1-NN 餘弦相似度分佈」與「PCA 特徵值衰減（內在維度）」，確認無重複向量且幾何結構一致。
  2. **原文文字擴增（同類段落重組）**：
     - 從同類別／相近語意的 2–3 篇真實文件中抽取片段重組，維持原始文本長度的經驗分佈與中英比例，避免出現完全相同的重複文件。
  3. **Metadata 合成（確定性 Selectivity 設計）**：
     - 由於原始 10K CSV 僅含 `chunk_content` 與 `chunk_embedding`，系統會以固定亂數種子為 10K 原始資料與 990K 擴增資料合成一致的 Metadata 欄位（`status` 50% active、`category` 20 類、`tenant_id` 1,000 個含 Zipf 偏斜、`created_at` 橫跨 1 年），確保 B3 的 50% / 10% / 1% / 0.1% 四段過濾測試可精確重現。

### 3.4 Ground Truth（基準答案）

- **ANN Ground Truth**：針對 Track 1 (1M) 與 Track 2b (1M)，各準備 1,000 筆查詢向量（涵蓋無過濾與四種 Selectivity 過濾條件），離線使用 **FAISS `IndexFlatIP`（Exact Brute-force）** 算出精確 Top-100 IDs，計算 **Recall@10 / Recall@100**。
- **FTS / BM25 Ground Truth**：
  - Track 1（含 MIRACL qrels）：計算 **NDCG@10**、**MRR@10**（並分開統計純英文詞與中文詞查詢表現）。
  - Track 2b：保留 10K 原始真實文件做「Needle-in-a-Haystack」精準命中率測試，並統計三家 Top-10 結果重疊率與中／英文查詢各自命中率。

---

## 4. 實驗矩陣（Ingestion + Retrieval）

### Part A：Ingestion（寫入、建索引與秒級可見性）

每次測試皆同時啟用 **ANN 索引 + FTS/BM25 索引 + Metadata 索引**。

#### A1. 全量批次匯入（1M 筆）
- **Mode 1（Load-then-Index）**：先寫入 1M 筆原始資料，再建立 FTS 與 ANN 索引。
- **Mode 2（Index-while-Loading）**：預先建好所有索引，以 batch size = `500` 持續寫入至 1M 筆。
- **指標**：寫入吞吐（docs/sec）、Write Time 與 Index Build Time（分開記錄）、峰值 CPU / RAM / Disk IOPS、最終磁碟佔用（原始 / FTS / ANN / 總計）、常駐記憶體（RSS）與是否發生 OOM。

#### A2. 增量即時寫入／更新／刪除（Streaming Upsert & Delete）
- 在 1M 基準庫上執行 20,000 次異動（60% Insert / 30% Update 含改字與改向量 / 10% Delete），測 batch size = `1`、`50`、`500`。
- **指標**：p50 / p95 / p99 寫入延遲、吞吐（ops/sec）。

#### A3. 秒級可見延遲（Time-to-Visibility / Freshness）— **P0 重點**
- 寫入帶唯一標記的探針文件後，每 50ms 輪詢查詢（分別測 **FTS** 與 **ANN**），紀錄從 Write Ack 到可被 Top-10 搜到的延遲（p50 / p95 / p99）：
  - **情境 1 — Idle（低負載）**：單純量測基礎可見延遲。
  - **情境 2 — Sustained Write（持續寫入）**：背景維持 `50 / 200 / 500 docs/sec` 持續寫入，量測可見延遲是否仍守在 **≤ 1–2s** 內。
  - **觀察重點**：PG（Commit 即立即可見，看高寫入下的 Commit 延遲）vs. ES（`refresh_interval=1s` vs `5s` 的吞吐與 CPU 代價）vs. MongoDB（`mongod` → `mongot` 在持續寫入下是否產生同步延遲堆積）。

#### A4. 大量異動後的索引退化（Post-Churn Health）
- 在 1M 資料上執行 20% Delete + 20% Update，比較維護前 vs. 維護後（PG `VACUUM` / ES `_forcemerge` / MongoDB compact）的索引膨脹率、Recall@10 與查詢延遲變化。

---

### Part B：Retrieval（檢索效能、準確度與過濾能力）

> **公平比較原則**：所有 ANN 速度比較皆**先對齊相同 Recall@10 門檻（≥ 0.95 為主，輔以 0.90 / 0.98）**，再比較 Latency、QPS 與資源用量。

#### B1. 純 ANN 檢索（Recall@10 vs. Latency / QPS Pareto 曲線）
- 掃描各引擎搜尋參數（PG `hnsw.ef_search`、ES `num_candidates`、MongoDB `numCandidates`），繪製 Pareto 曲線。
- 測試 Top-K：`K = 10`（主指標）、`K = 50`（未來應用層 RRF 候選集大小）。

#### B2. 純 FTS / BM25 檢索（直接吃中英原文）
- 查詢分層測試（分開報表以凸顯原文切詞特性）：
  1. **英文／代碼關鍵字查詢**（1–3 詞）
  2. **中文關鍵字查詢**（2–6 字詞彙）
  3. **中英混合自然語句**（5–20 詞）
- Top-K：`K = 10`、`K = 50`。
- **指標**：p50 / p95 / p99 Latency、QPS、命中率（非空結果率）、相關性（Track 1 的 NDCG@10 / MRR@10）。

#### B3. Metadata Filtered Search（過濾檢索）— **P0 重點**
分別對 **ANN + Filter** 與 **FTS + Filter** 測試四段 Selectivity（過濾後剩餘筆數比例）：

| Selectivity 等級 | 1M 剩餘量 | 測試條件型態 |
| :--- | :--- | :--- |
| **寬鬆（~50%）** | ~500K 筆 | 低基數布林／狀態欄 |
| **中等（~10%）** | ~100K 筆 | 類別精確比對或時間區間 |
| **嚴格（~1%）** | ~10K 筆 | 高基數等值過濾（如單一 `tenant_id`） |
| **極嚴格（~0.1%）** | ~1K 筆 | 複合條件（如 `tenant_id` + 時間區間／類別） |

- **指標**：各選擇率下的 **Recall@10**、**結果不足 K 筆比率**、**p50 / p95 / p99 Latency**。

#### B4. 併發壓測與邊寫邊讀（Concurrency & Mixed Workload）
- **純讀併發**：Concurrency = `1, 8, 16, 32, 64`（分別測 ANN、FTS 及帶 Filter 版本），找出 QPS 上限與 **p99 尾延遲**。
- **混合讀寫（Mixed Workload）**：前景維持 16 併發查詢，背景同時以 `50 / 200 docs/sec` 寫入並維持秒級可見設定，觀察前景 **p99 抖動（Jitter）**、背景 **Freshness 延遲** 與 CPU/RAM 飽和狀況。

#### B5. Cold vs. Warm Cache 與向量量化（16 GiB 記憶體關鍵測試）
- **Cold vs. Warm**：重啟 Pod 清除 Page Cache 後測首 100 筆查詢延遲，對比預熱 500 筆後的穩態延遲。
- **量化壓縮對照（在 `4 CPU / 16 GiB` 下特別關鍵）**：
  - PG：`vector(1024)` (fp32) vs. `halfvec(1024)` (fp16) vs. `bit(1024)` (binary + rescore)
  - ES：`hnsw` (float) vs. `int8_hnsw` vs. `bbq_hnsw`
  - MongoDB：`none` vs. `scalar` vs. `binary`
  - **指標**：RAM 節省幅度、能否避免 16 GiB 記憶體瓶頸（磁碟換頁驟減）、Recall@10 損失、p95 延遲與索引建立速度變化。

### Part C：系統資源監控（CPU & Memory 全程採集）

除了 Latency、QPS、Recall 與 Freshness 之外，**每一個 Ingestion 與 Retrieval 階段皆強制同步監控 DB 端的 CPU 與 Memory 狀態**：

- **採樣頻率**：背景獨立監控執行緒每 **1 秒** 採集一次容器／Pod 指標，並依實驗階段（例如 `A1_bulk_write`、`A1_index_build`、`B1_ann_ef100`）切分標記。
- **雙環境採集來源**：
  - **Docker 模式**：透過 `docker stats` / Docker Engine API 取得 CPU cores、CPU %、Memory RSS/Usage、Memory %、Block I/O、Net I/O。
  - **Kubernetes 模式**：支援 **Kubernetes Metrics API (`kubectl top pods --containers`)** 與 **Prometheus / cAdvisor** 查詢（分容器記錄，MongoDB 同時記錄 `mongod`、`mongot` 及兩者加總）。
- **記錄與報表指標**：
  - 原始時間序列存檔（`results/<run_id>/resources/<phase>.jsonl`）
  - 每個階段自動彙整：`cpu_cores_avg`、`cpu_cores_p95`、`cpu_cores_max`、`mem_gib_avg`、`mem_gib_p95`、`mem_gib_max`、`mem_pct_max`，直接並列於 Latency / QPS / Recall 總表中，並產出 CPU/Memory 趨勢圖。

---

## 5. 專案架構與實作路線圖（`vec_eval`）

```text
vec_eval/
├── docs/
│   └── experiment_design.md          # 本實驗設計文件（已定案）
├── configs/
│   ├── dataset_prod.yaml             # 10K Production CSV 欄位映射設定
│   └── benchmark_1m.yaml             # 實驗參數與目標 Recall / 併發設定
├── infra/
│   ├── docker-compose/               # 本地開發 & Track 2a (10K) 驗證
│   │   ├── docker-compose.postgres.yml
│   │   ├── docker-compose.mongodb.yml    # mongod (RS) + mongot
│   │   └── docker-compose.elasticsearch.yml
│   └── charts/                       # K8s Helm Charts (統一 4 CPU / 16 GiB)
│       ├── vec-eval-postgres/
│       ├── vec-eval-mongodb/
│       ├── vec-eval-elasticsearch/
│       └── vec-eval-runner/
├── data/
│   ├── prepare_public.py             # Track 1：公開中英資料 + BGE-M3 1024d
│   ├── augment_prod.py               # Track 2：10K CSV → 標準 Parquet + 1M 科學擴增
│   └── build_ground_truth.py         # FAISS Exact KNN Ground Truth
├── src/
│   ├── adapters/                     # 統一介面：ingest / upsert / delete / search_ann / search_fts
│   │   ├── base.py
│   │   ├── postgres_adapter.py
│   │   ├── mongodb_adapter.py
│   │   └── elasticsearch_adapter.py
│   ├── workloads/                    # A1-A4 Ingestion & Freshness / B1-B5 Retrieval
│   └── metrics/                      # Recall@K, NDCG@K, Latency, K8s/Docker 資源監控
└── reports/                          # 自動生成對比圖表與評測總結
```

### 建議執行順序
1. **Milestone 1（基礎設施）**：建立 Docker Compose + 三套 K8s Helm Charts（統一 `4 CPU / 16 GiB` 配額），在本地與 K8s 驗證三個 DB 皆可健康啟動與連通。
2. **Milestone 2（資料管線）**：建立 Track 2 CSV 載入與 `10K → 1M` 擴增腳本、Track 1 公開資料準備腳本，以及 FAISS Exact Ground Truth 生成腳本。
3. **Milestone 3（Adapter & Benchmark 引擎）**：實作三家 DB Adapter 與 A1–A4 / B1–B5 Workload，先在本地 **Track 2a (10K)** 跑通全流程驗證。
4. **Milestone 4（K8s 正式 1M 壓測與報告）**：部署至 K8s 執行 Track 1 (1M) 與 Track 2b (1M) 完整評測，自動產出對比報表與選型建議。
