# Track 1 公開資料集（10K × 1024d）實測執行紀錄與耗時總結

本文件完整記錄本次在本地 Docker 環境使用公開中英 1024 維資料集（Track 1, 10K 筆）對 **PostgreSQL (`pgvector` + 原生 `tsvector`/GIN)**、**Elasticsearch (8.17.3 Basic)** 與 **MongoDB (Community 8.2 + `mongot` 1.79.1)** 執行全套實驗（`A1–A4`、`B1–B4` 含 Closed-Loop / Open-Loop 併發壓測）的執行流程、各階段精確耗時、過程中發現並修正的程式／設定問題，以及關鍵數據觀察。

完整數據表格與圖表請見：[comparison_report.md](comparison_report.md)（原始 JSON 存於 [summaries/](summaries/)）。

---

## 1. 實測環境與資源配額

| 項目 | 設定值 |
| :--- | :--- |
| **主機與容器引擎** | macOS Apple Silicon (`ARM64`), OrbStack (`10 vCPU / 15.67 GiB RAM`, Linux kernel `7.0.14`) |
| **單一 DB 資源上限（公平對齊）** | **`4.0 vCPU / 8 GiB RAM`**（配合本機 15.67 GiB 上限避免 OOM）<br>• PostgreSQL：`4C / 8G`（`shared_buffers=2GB`, `effective_cache_size=6GB`, `maintenance_work_mem=2GB`）<br>• Elasticsearch：`4C / 8G`（`ES_JAVA_OPTS="-Xms3g -Xmx3g"`, Off-heap `5G`）<br>• MongoDB：`mongod 1.5C / 2G` + `mongot 2.5C / 6G`（`MONGOT_JAVA_OPTS="-Xms2g -Xmx2g"`） |
| **執行隔離紀律** | 每次僅啟動單一家 DB，跑完立即 `docker compose down -v` 清除容器與 Volume 再換下一家 |
| **資料集（Track 1 公開中英 10K）** | `CohereLabs/wikipedia-2023-11-embed-multilingual-v3`（`6,500` 中文 + `3,500` 英文，**1024 維 `float32`**），`1,000` 筆獨立 held-out 查詢向量 + Exact KNN Ground Truth（實際過濾選擇率：`49.46%` / `10.80%` / `1.03%` / `0.12%`） |
| **執行階段** | `a1,a2,a3,b1,b2,b3,b4,a4`（含 Closed-Loop `c=1,4,8,16` 持續 6s + Open-Loop `10,50,100 QPS` 持續 6s + Mixed 10s + A4 10% Churn） |
| **資源監控** | `docker stats --no-stream` 每 1 秒採集，記錄 `cpu_cores`、`mem_gib` 與單容器明細 |

---

## 2. 執行流程與實際指令

### Step 1：準備 Track 1 公開 10K × 1024d 資料集與 Ground Truth
```bash
.venv/bin/vec-eval prepare-public --config configs/dataset_public.yaml --total-docs 10000
# 產出：data/processed/track1_public/{docs_10k.parquet (38M), queries_10k.parquet (4.1M), ground_truth_10k.parquet (2.8M)}
```

### Step 2：依序啟動單一家 DB 並跑完全套評測
```bash
# 1. PostgreSQL（避開本機既有 5432 容器，改掛 host port 15432）
PG_HOST_PORT=15432 DB_CPUS=4.0 DB_MEM_LIMIT=8g PG_SHM_SIZE=2g \
  PG_SHARED_BUFFERS=2GB PG_EFFECTIVE_CACHE_SIZE=6GB PG_MAINTENANCE_WORK_MEM=2GB \
  docker compose -f infra/docker-compose/docker-compose.postgres.yml up -d --wait
.venv/bin/vec-eval run --config <run_config.yaml> --db postgres --phases a1,a2,a3,b1,b2,b3,b4,a4
docker compose -f infra/docker-compose/docker-compose.postgres.yml down -v

# 2. Elasticsearch
DB_CPUS=4.0 DB_MEM_LIMIT=8g ES_JAVA_OPTS="-Xms3g -Xmx3g" \
  docker compose -f infra/docker-compose/docker-compose.elasticsearch.yml up -d --wait
.venv/bin/vec-eval run --config <run_config.yaml> --db elasticsearch --phases a1,a2,a3,b1,b2,b3,b4,a4
docker compose -f infra/docker-compose/docker-compose.elasticsearch.yml down -v

# 3. MongoDB Community 8.2 + mongot 1.79.1
MONGOD_CPUS=1.5 MONGOD_MEM_LIMIT=2g MONGOT_CPUS=2.5 MONGOT_MEM_LIMIT=6g MONGOT_JAVA_OPTS="-Xms2g -Xmx2g" \
  docker compose -f infra/docker-compose/docker-compose.mongodb.yml up -d --wait
.venv/bin/vec-eval run --config <run_config.yaml> --db mongodb --phases a1,a2,a3,b1,b2,b3,b4,a4
docker compose -f infra/docker-compose/docker-compose.mongodb.yml down -v

# 4. 彙整對比報表與 4 張圖表
.venv/bin/vec-eval report --results-dir results --output-dir reports/public_10k
```

---

## 3. 各階段花費時間總表（秒）

| 階段 / 步驟 | PostgreSQL (`pgvector`) | Elasticsearch (`8.17.3`) | MongoDB (`8.2 + mongot`) | 說明 |
| :--- | ---: | ---: | ---: | :--- |
| **容器啟動至 Healthy** | **5.6s** | ~80.0s *(含首次拉取映像)* | **14.0s** *(映像已快取)* | MongoDB 含 `mongod` (8.6s) + RS 初始化 + `mongot` (13.5s) |
| **A1 全量寫入 + 建索引** | **7.21s** | 15.54s | 56.62s | PG `COPY` 2.9s + 建索引 2.9s；MongoDB 寫入僅 1.7s 但 `mongot` 建雙索引需 53.4s |
| **A2 增量 Upsert / Delete** | 6.34s | 6.03s | **3.99s** | `batch_size = 1, 50`，共 500 ops/tier |
| **A3 秒級可見性（Freshness）** | **2.77s** | 41.04s | 41.49s | PG Commit 即見；ES 與 `mongot` 每次探針約 1s 可見（共 40 次探針） |
| **B1 純 ANN Pareto (K=10, 50)** | 52.62s | **15.11s** | 15.23s | PG 在 10K 資料 `ef_search>=40` 時觸發 Planner 選用 Seq Scan（詳見第 5 節） |
| **B2 純 FTS / BM25 (En/Zh/Mixed)** | 12.00s | 11.96s | **11.70s** | 含 K=10 與 K=50 × 3 種語系分層 |
| **B3 Metadata Filter (50%→0.1%)** | 18.14s | **16.09s** | **16.09s** | 含 ANN + FTS 各 4 段過濾選擇率 |
| **B4 高併發壓測（Closed + Open + Mixed）** | 105.53s | **101.52s** | 109.50s | 12 組 Closed-Loop (各 6s) + 3 組 Open-Loop (各 6s) + Mixed (10s) |
| **A4 異動退化 + 維護作業** | 26.11s | 7.99s | **3.17s** | 10% 刪除 + 10% 更新 + `VACUUM`/`_forcemerge`/`compact` |
| **監控階段加總耗時** | **230.72s** | **215.28s** | **257.79s** | 純 Benchmark 執行端到端約 **3.6 – 4.4 分鐘／家** |
| **容器清理（`down -v`）** | 0.5s | 2.7s | 5.9s | — |

> Track 1 公開 10K 資料下載與 Exact KNN Ground Truth 計算約耗時 **~1 分 40 秒**（一次性離線成本）。

---

## 4. 實測過程發現並同步修正的程式／設定問題

透過實際端到端執行三家 DB，共抓出並修正了 **6 項實戰問題**（均已同步修復 Docker Compose 與 Kubernetes Helm Charts）：

1. **Host Port 衝突保護**：本機已有既有容器佔用 `5432` port → 三份 Docker Compose 全面加上 `${PG_HOST_PORT:-5432}`、`${MONGO_HOST_PORT:-27017}`、`${ES_HOST_PORT:-9200}` 彈性埠號映射。
2. **MongoDB 版本不相容 `useGrpcForSearch`**：`mongodb-community-search` (`mongot` 1.79.1) 需要 **MongoDB Community Server 8.2+**，8.0 會報 `Unknown --setParameter 'useGrpcForSearch'` → Docker Compose 與 Helm Chart 同步升級至 `mongodb/mongodb-community-server:8.2-ubuntu2204`。
3. **Linux 6.19+ / 7.0 核心 `tcmalloc` 相容性**：OrbStack Linux 7.0 核心會觸發 MongoDB 預設 entrypoint 阻擋 → 加上官方 `GLIBC_TUNABLES=glibc.pthread.rseq=0` 並直接以 `mongod --config /etc/mongod.conf` 啟動。
4. **MongoDB keyfile 權限與格式**：`mongodb-community-server:8.2-ubuntu2204` 內建使用者 UID 為 **`1000`**（非 `999`），且 Replica Set keyfile 僅允許標準 Base64 字元（不可含 `-`）→ 同步修正 Docker Compose 與 Helm Chart。
5. **MongoDB Localhost Exception 跨容器初始化失敗**：初次免驗證 `rs.initiate()` 必須從 **`127.0.0.1`** 發起 → Docker Compose 的 `mongo-rs-init` 改用 `network_mode: "service:mongod"`；K8s Helm Chart 改用 `mongod` 容器內 `lifecycle.postStart` 透過 `127.0.0.1:27017` 自動初始化。
6. **`mongot` v1.79.1 設定檔路徑與 Auth 格式**：新版映像讀取 `/mongot-on-prem/config.default.yml`（非 `/mongot-community/`），且 `syncSource.replicaSet` 必須使用巢狀 `scramAuth` 區塊 → 同步修正 Docker Compose 與 Helm Chart。
7. **PostgreSQL SSD 成本參數補強**：10K 小表測試時發現 PG Planner 在 `ef_search >= 40` 時因預設 `random_page_cost=4.0` 誤退回 Seq Scan → 已於 Docker Compose 與 K8s Helm Chart 補上 `random_page_cost=1.1`（SSD 標準調優），供後續 10K / 1M 測試使用。

---

## 5. 本次 10K 公開資料集核心數據亮點

1. **寫入與索引建立（A1）**：
   - **PostgreSQL** 總時間最快（寫入 `3,420 docs/s` + 建索引 `2.89s` = `7.2s`，記憶體峰值僅 `2.23 GiB`）。
   - **MongoDB** 寫入 `mongod` 最快（`5,850 docs/s`），但 `mongot` 非同步建索引最耗時（`53.4s`）。
   - **Elasticsearch** 寫入同時建構段索引（`763 docs/s` + `0.79s` refresh），基礎記憶體佔用最高（`3.63 GiB`，45% 預算）。
2. **秒級即時可見性（A3）**：
   - **PostgreSQL** 表現無可挑剔：**FTS p95 = `1.1 ms`、ANN p95 = `43–47 ms`**（強一致即時可搜）。
   - **Elasticsearch**（`refresh_interval=1s`）與 **MongoDB (`mongot`)** 在 20 docs/s 背景寫入下皆穩定維持 **p95 ≈ `1,050–1,090 ms`**（0 timeouts），剛好達標 1 秒級 SLA。
3. **中英原文 FTS / BM25 命中率（B2 — 重大差異）**：
   - **Elasticsearch (`cjk`)** 與 **MongoDB (`lucene.cjk`)** 命中率完全一致：`en = 98%`、**`zh = 100%`**、**`mixed = 100%`**（延遲 ES `p95 = 2.2–3.7 ms` 優於 MongoDB `p95 = 7.0–7.6 ms`）。
   - **PostgreSQL 原生 `tsvector('simple')`**：`en = 63.5%`、**`zh = 18.0%`**、**`mixed = 2.0%`** — 實證直接吃無空白中文原文時，原生 `tsvector` 幾乎無法命中中文查詢，若選用 PG 必須搭配額外中文分詞方案。
4. **高併發請求回應（B4 Closed-Loop `c=1..16` & Open-Loop `10..100 QPS`）**：
   - **Elasticsearch**：FTS 併發之王（`c=16` 達 **3,690 QPS, p95 = 7.08 ms**），ANN `c=16` 達 **1,460 QPS (p95 = 18.0 ms)**，Open-Loop 100 QPS 達 100% <100ms SLA（E2E `p95 = 8.88 ms`）。
   - **MongoDB (`mongot`)**：多併發擴展驚豔！單執行緒雖略慢於 ES，但 `c=16` 時 **ANN 衝上 2,010 QPS (p95 = 12.9 ms)**、**ANN+Filter(1%) 衝上 2,440 QPS (p95 = 15.3 ms)**，Open-Loop 100 QPS 同樣 100% <100ms SLA（E2E `p95 = 12.7 ms`）。
   - **PostgreSQL**：受限於 10K 小表 `ef_search=80` 退回 Seq Scan（預設 `random_page_cost=4.0`），純 ANN 在 `c=8` 即打滿 4 顆 CPU（Open-Loop 100 QPS 出現 8.83% 過載丟棄）；但帶 B-Tree 過濾的 `ANN+Filter(1%)` 達 **1,640 QPS (p95 = 7.29 ms)**。進入 K8s **1M 規模**並啟用 `random_page_cost=1.1` 後，PG 的真實 HNSW 併發實力會更準確顯現。
