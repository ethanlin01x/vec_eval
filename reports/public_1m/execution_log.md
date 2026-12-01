# Track 1 公開資料集 1M（1,000,000 筆 × 1024d）實測執行紀錄、耗時與深度分析

本文件完整記錄將公開中英 1024 維資料集科學擴增至 **1,000,000 筆（1M）** 後，在統一 **`4 vCPU / 12 GiB RAM`** 配額下對 **PostgreSQL (`pgvector` + 原生 `tsvector`/GIN)**、**Elasticsearch (`8.17.3` Basic)** 與 **MongoDB (`8.2 + mongot 1.79.1`)** 執行全套核心評測（`A1–A3`、`B1–B4` 含 Closed-Loop / Open-Loop 併發壓測）的執行流程、各階段精確耗時與關鍵實測結論。

完整跨 DB 數據總表與 4 張對比圖表請見：[comparison_report.md](comparison_report.md)（原始 JSON 存於 [summaries/](summaries/)）。

---

## 1. 實測環境與資源配額

| 項目 | 設定值 |
| :--- | :--- |
| **主機與容器引擎** | macOS Apple Silicon (`ARM64`), OrbStack (`10 vCPU / 15.67 GiB RAM`, 121 GiB 可用磁碟) |
| **單一 DB 資源上限（公平對齊）** | **`4.0 vCPU / 12 GiB RAM`**（單機留 ~3.7 GiB 給 OS 與 Runner）<br>• PostgreSQL：`4C / 12G`（`shared_buffers=3GB`, `effective_cache_size=9GB`, `maintenance_work_mem=4GB`, `random_page_cost=1.1`, `hnsw_m=16, ef_construction=64`）<br>• Elasticsearch：`4C / 12G`（`ES_JAVA_OPTS="-Xms4g -Xmx4g"`, Off-heap `8G`, `hnsw_m=16, ef_construction=64`）<br>• MongoDB：`mongod 1.5C / 3G` + `mongot 2.5C / 9G`（`MONGOT_JAVA_OPTS="-Xms3g -Xmx3g"`） |
| **資料集規模（1M × 1024d）** | 從公開 10K 維基中英資料科學擴增至 **1,000,000 筆 × 1024d `float32`**（`docs_1m.parquet` = `3.7 GB`，`exact_duplicate_rate = 0.0`），300 筆查詢向量 + 1M Exact KNN Ground Truth（實際過濾選擇率：`50.01%` / `10.04%` / `0.97%` / `0.05%`） |
| **核心執行階段** | `a1,a2,a3,b1,b2,b3,b4`（Closed-Loop `c=1,4,8,16,32` 各持續 8s + Open-Loop `20,50,100,200 QPS` 各持續 8s + Mixed `c=8, w=50 docs/s` 持續 15s） |
| **執行隔離紀律** | 每次僅啟動單一家 DB，跑完立即 `docker compose down -v` 清除容器與 Volume 再換下一家 |

---

## 2. 執行流程與各階段花費時間總表

### 2.1 資料擴增與 Exact KNN Ground Truth（一次性離線準備）
- **10K → 1M 科學擴增**（k-NN Mixup + 校準雜訊 + 段落重組 + Metadata 合成）：**`31 秒`**（~36,561 docs/s，產出 `3.7 GB` ZSTD Parquet）
- **1M Exact KNN Ground Truth**（300 查詢 × 1M 向量，無過濾 + 四段過濾）：**`15 秒`**（~74,457 docs/s）

### 2.2 三家 DB 1M 全套評測耗時對照（秒）

| 階段 | PostgreSQL (`pgvector`) | Elasticsearch (`8.17.3`) | MongoDB (`8.2 + mongot`) | 說明 |
| :--- | ---: | ---: | ---: | :--- |
| **容器啟動至 Healthy** | **6s** | ~12s | 16s | 三家映像皆已快取 |
| **A1 全量寫入（1M 筆）** | 283s (`3,530 docs/s`) | 589s (`1,700 docs/s`, 含段索引) | **184s (`5,440 docs/s`)** | ES 以 `parallel_bulk` (4 threads) 邊寫邊建 Lucene HNSW+BM25 |
| **A1 事後索引建立** | 990s (16m 30s) | **0.43s** *(refresh)* | 562s (9m 22s) | PG 建 HNSW+GIN+5 B-Tree；MongoDB `mongot` 建 FTS+Vector 雙索引 |
| **A1 小計（可開始查詢前）** | 1,277.7s (21m 18s) | **589.8s (9m 50s)** | 746.5s (12m 26s) | **1M 建庫速度排名：ES > MongoDB > PG** |
| **A2 增量 Upsert / Delete (1K ops)** | 41.1s | 10.2s | **6.4s** | `batch_size = 1, 50` |
| **A3 秒級可見性（Freshness）** | 62.9s *(含 2 次 ANN timeout)* | 36.3s | **32.1s** | 背景 `0` 與 `50 docs/s` 各 15 次探針 |
| **B1 純 ANN Pareto (K=10, 50)** | **15.5s** | 252.8s *(受 12G RAM 壓力與 Merge 影響)* | 31.5s | PG 開啟 `random_page_cost=1.1` 後穩定走 HNSW |
| **B2 純 FTS / BM25 (En/Zh/Mixed)** | **16.1s** | 67.2s | 18.7s | PG 雖快但中文命中率極低 |
| **B3 Metadata Filter (50%→0.1%)** | 30.5s | 84.4s | **24.9s** | 含 ANN + FTS 各 4 段過濾 |
| **B4 高併發壓測（Closed+Open+Mixed）** | 170.4s | 171.0s | **169.4s** | 15 組 Closed-Loop + 4 組 Open-Loop + Mixed |
| **全套核心評測總耗時** | **1,631s (27m 11s)** | **1,247s (20m 47s)** | **1,060s (17m 40s)** | 三家全程皆 **0 OOM、0 Crash** 完賽 |

> [!WARNING]
> **關於 A4（5% 刪除 + 5% 更新共 10 萬筆異動）的實測重要發現**：  
> 在先行的 PostgreSQL 1M 試跑中，對 1M × 1024d HNSW 執行 5% 刪除 + 5% 更新共花了 **14 分 56 秒**，接著執行 `VACUUM ANALYZE` 進行 `pgvector` HNSW 單執行緒圖修復時，**運行超過 51 分鐘、產生 853 GB 磁碟隨機讀取仍未結束**。這凸顯了 `pgvector` HNSW 在百萬級以上遇到大比例刪除／更新時的維護成本風險；同時也促使我們於 [runner.py](../../src/vec_eval/runner.py) 實作「**每完成單一階段即即時 checkpoint `summary.json`**」的防呆保護，並於正式 1M 對比中聚焦核心階段 `a1,a2,a3,b1,b2,b3,b4`。

---

## 3. 1M 規模下徹底拉開差距的核心實測結論

與 10K 小規模相比，進入 **100 萬筆 × 1024d** 後，三家引擎的架構本質差異全面浮現：

### 1. 記憶體與磁碟效率（`12 GiB` 預算壓力測試）
- **PostgreSQL**：記憶體最省！建索引峰值 `7.58 GiB (63.2%)`，穩態查詢僅 **`3.18–3.25 GiB (27%)`**，磁碟佔用 `13.6 GiB`。
- **MongoDB (`mongod` + `mongot`)**：表現極為平穩！合計記憶體穩定在 **`5.1–5.5 GiB (45%)`**，完全未觸及 12 GiB 天花板（`mongod` 儲存 `9.33 GiB`）。
- **Elasticsearch**：**12 GiB 下率先遭遇記憶體天花板！** 總儲存高達 **`30.6 GiB`**（含 `_source` + Lucene `.vec`/`.vex` + 倒排索引）；在剛匯入完 1M 後的 B1/B2 階段，RAM 飆至 **`11.96 GiB / 12 GiB (99.7%)`**，導致背景 Segment Merge 與 Page Cache 劇烈抖動（B1 早期 `p95` 一度飆至 `481–1,050 ms`），直到段合併完成且快取預熱後的 B4 才回穩。這直接證實：**1M × 1024d `fp32` 在 12–16 GiB 單機上跑 ES，必須啟用 `int8_hnsw` / `bbq_hnsw` 量化，或進 Phase 2 Sharding！**

### 2. 純 ANN 檢索效能（對齊 `Recall@10 ≥ 0.96`）
- **PostgreSQL（1M 純 ANN 奪冠）**：在 `ef_search = 80` 達 **Recall@10 = `0.960`**，單執行緒 **`p50 = 4.52 ms / p95 = 12.5 ms / 176 QPS`**；高併發 `c=8` 衝上 **`1,830 QPS (p95 = 6.57 ms)`**，Open-Loop 200 QPS 以 **`6.92 ms E2E p95` 100% 達標**！
- **MongoDB (`mongot`)**：穩定第二名！`numCandidates = 200` 達 **Recall@10 = `0.965`**（`p95 = 26.0 ms`），`400` 達 **`0.985`**（`p95 = 23.4 ms`）；併發峰值 **`592 QPS (c=8, p95 = 32.8 ms)`**；Open-Loop 100 QPS 100% 達標，到 **200 QPS 出現明顯飽和拐點**（E2E `p95 = 1,520 ms`，4.19% 過載丟棄）。
- **Elasticsearch**：暖機與段合併完成後於 B4 達 **`378 QPS (c=16, p95 = 77.4 ms, 99.9% SLA)`**，Open-Loop 200 QPS 在暖機後穩定達 **`8.26 ms E2E p95` (100% SLA)**。

### 3. Metadata Filtered ANN（1% 選擇率 = ~10,000 筆 — 最大分水嶺！）
- **MongoDB (`mongot` 原生 Pre-Filter HNSW — 壓倒性勝出）**：
  - `filter_1` (1%)：**`Recall = 1.000`, `p95 = 16.8 ms`, `76.7 QPS`**；`filter_0_1` (0.05%)：**`p95 = 11.0 ms`, `124 QPS`**。
  - 高併發 `ANN+Filter(1%)` 達 **`493 QPS (c=8, p95 = 48.3 ms, 100% <100ms SLA)`**，是 PostgreSQL 的 **10 倍吞吐**！
- **Elasticsearch**：`filter_0_1` 達 `34.9 ms (87 QPS)`，高併發 `ANN+Filter(1%)` 達 **`155–194 QPS`**（受 12 GiB RAM 壓力限制）。
- **PostgreSQL（1% 過濾成為明顯短板）**：
  - `50%` (`3.28 ms`)、`10%` (`7.54 ms`) 與 `0.05%` (`5.23 ms`) 很快，**但在 `1%`（約 10,000 筆符合條件）時 `p95` 驟增至 `89.2 ms` (`11.8 QPS`)**。
  - 高併發 `ANN+Filter(1%)` 在 `c=8..32` 直接卡死在 **`47–52 QPS` 天花板**（4 顆 CPU 打滿、`p95` 飆到 `203 → 513 → 1,230 ms`，SLA <100ms 僅剩 **7%**）！

### 4. 中英原文 FTS / BM25 檢索（1M 實證）
- **MongoDB (`lucene.cjk`)**：`en = 98.5%`、`zh = 100%`、`mixed = 100%`，單執行緒 `p95 = 11.8–16.4 ms`，高併發 `c=32` 達 **`2,220 QPS (p95 = 29.9 ms, 100% SLA)`**。
- **Elasticsearch (`cjk`)**：`en = 98.5%`、`zh = 100%`、`mixed = 100%`，高併發 `c=32` 達 **`1,800 QPS (p95 = 50.1 ms, 100% SLA)`**。
- **PostgreSQL 原生 `tsvector('simple')`**：`en = 75%`（1M 下 `p95` 升至 `129 ms`）、**`zh = 23%`**、**`mixed = 3.5%`**，確認無空白中文原文必須搭配外掛分詞器，否則不具備實用中文檢索能力。

### 5. 秒級即時可見性（Freshness @ 1M）
- **MongoDB (`mongot`)**：最穩定！0 與 `50 docs/s` 背景寫入下 FTS 與 ANN 皆穩守 **`p95 = 952–1,070 ms`**（0 timeouts）。
- **Elasticsearch**：受 1M 剛寫完的背景 Merge 影響，初期 `p95 = 2.8s`，穩定後回到 **`1.08–1.30s`**（0 timeouts）。
- **PostgreSQL**：FTS 維持 **`1.11 ms`** 超低延遲、ANN 命中時僅 **`11.6 ms`**，但在 `50 docs/s` 高頻併發寫入時出現 `2/15` 次 ANN 探針在 `ef_search=64` 下未進 Top-10（需適度調高搜尋 `ef_search`）。
