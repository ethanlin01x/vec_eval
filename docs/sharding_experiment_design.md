# Phase 2：大規模 DB Sharding 效能評測實驗設計（PostgreSQL vs. MongoDB vs. Elasticsearch）

> **前提**：延續 [experiment_design.md](experiment_design.md)（Phase 1 單節點 `4 vCPU / 16 GiB RAM` 基準），當資料規模超過單機記憶體甜區（例：**3M ~ 10M+ 筆 × 1024 維向量**，原始向量即達 12–41 GB，HNSW + FTS 索引達 25–90 GB）時，必須透過 **水平分片（Sharding）** 擴充容量與吞吐。  
> 本文件定義如何公平且科學地評測三家開源 DB 在多節點分片架構下的 **擴展效率（Scaling Efficiency）**、**路由策略權衡（Scatter-Gather vs. Targeted Routing）**、**尾延遲放大效應（Tail Latency Amplification）** 與 **熱點偏斜（Hot-Shard Skew）**。

---

## 1. 為什麼向量 + 全文檢索的 Sharding 特別難測？

單純的 KV 或 OLTP 分片大多只看單鍵點查，但 **ANN + FTS/BM25** 分片會遇到四個獨特現象，這也是本階段評測的核心重點：

1. **Scatter-Gather 尾延遲放大（Straggler Amplification）**：
   - 當查詢不帶 Shard Key（例如全域語意搜尋）時，協調者必須向全部 $S$ 個分片並行發起查詢，整體延遲取決於**最慢的那個分片**：
     $$T_{\text{global}} = \max(T_1, T_2, \dots, T_S) + T_{\text{merge}} + T_{\text{network}}$$
   - 即使單分片 p95 表現優秀，在 $S=4$ 或 $8$ 時，全局 p99 仍可能顯著放大。
2. **Shard Key 選擇的兩難（均勻分佈 vs. 單分片路由）**：
   - **策略 A — Hash(`doc_id`)**：資料量、寫入與記憶體完全均勻，**但所有查詢（即使帶 `tenant_id` 過濾）都必須 Scatter-Gather 全部 $S$ 個分片**。
   - **策略 B — Hash(`tenant_id`)**：帶 `tenant_id` 過濾的查詢只需打 **1 個分片（Targeted Routing）**，延遲極低且 QPS 幾乎線性放大；**但真實業務租戶呈 Zipf 長尾分佈，超級大租戶會造成單一分片 CPU / Memory 過載（Hot-Shard Skew）**。
3. **跨分片 ANN Recall 與 Candidate 過度取樣（Oversampling）**：
   - 若全域要取 Top-$K$，各分片需要各自取回 Top-$K_{\text{shard}}$（通常 $K_{\text{shard}} = K$ 或 $1.5K$）再由協調者合併排序。若各分片內圖大小縮小，需驗證全局 Recall@10 是否與單節點一致。
4. **跨分片 BM25 IDF 漂移（Distributed FTS Drift）**：
   - 預設分散式 BM25（如 ES `query_then_fetch`）各分片以「本地語料 IDF」計分，在分片不均或特定租戶集中時，不同分片的 BM25 分數基準不一致，可能影響全局 Top-10 排序（ES 可對照 `dfs_query_then_fetch` 的準確度與延遲代價）。

---

## 2. 三家 DB 的開源 Sharding 拓樸對照

```mermaid
flowchart TB
    Runner["vec-eval-runner Pod\n(獨立節點 + Metrics RBAC)"]
    Monitor["ResourceMonitor\n(每秒採集全分片 CPU/RAM + Skew)"]
    Runner --- Monitor

    subgraph PG["PostgreSQL 4-Shard (16C / 64G)"]
        PGR["ShardedAdapter\n(doc_id / tenant_id Router)"]
        PGR --> PG0["pg-0 (4C/16G)"]
        PGR --> PG1["pg-1 (4C/16G)"]
        PGR --> PG2["pg-2 (4C/16G)"]
        PGR --> PG3["pg-3 (4C/16G)"]
    end

    subgraph MG["MongoDB 4-Shard (16C / 64G)"]
        MGR["ShardedAdapter\n(doc_id / tenant_id Router)"]
        MGR --> MG0["mongo-0 (mongod+mongot 4C/16G)"]
        MGR --> MG1["mongo-1 (mongod+mongot 4C/16G)"]
        MGR --> MG2["mongo-2 (mongod+mongot 4C/16G)"]
        MGR --> MG3["mongo-3 (mongod+mongot 4C/16G)"]
    end

    subgraph ES["Elasticsearch 4-Node Native Cluster (16C / 64G)"]
        ESS["Service :9200\n(原生 Coordinator + routing)"]
        ESS --> ES0["es-0 (4C/16G)"]
        ESS --> ES1["es-1 (4C/16G)"]
        ESS --> ES2["es-2 (4C/16G)"]
        ESS --> ES3["es-3 (4C/16G)"]
    end

    Runner -. 單次僅壓測一家 .-> PGR
    Runner -. 單次僅壓測一家 .-> MGR
    Runner -. 單次僅壓測一家 .-> ESS
```

為確保公平，每個分片節點嚴格維持與 Phase 1 相同的單節點規格：**每分片 `4 vCPU / 16 GiB RAM / 100 GiB PVC`**。  
當擴展至 $S \in \{1, 2, 4\}$ 個分片時，總叢集資源預算完全一致：
- **1 Shard**：`4 vCPU / 16 GiB RAM`
- **2 Shards**：`8 vCPU / 32 GiB RAM`
- **4 Shards**：`16 vCPU / 64 GiB RAM`

| DB 引擎 | 分片實作架構（100% 開源） | Scatter-Gather 實作 | Targeted Routing（依 `tenant_id`） | 備註 |
| :--- | :--- | :--- | :--- | :--- |
| **Elasticsearch** | 原生多節點分散式叢集（StatefulSet `replicas: S`，`number_of_shards: S`，`number_of_replicas: 0`） | 內建協調節點自動執行（支援對照 `query_then_fetch` vs. `dfs_query_then_fetch`） | 寫入與查詢帶 `?routing=<tenant_id>`，直接路由單一主分片 | 原生內建分片與路由，運維門檻最低 |
| **PostgreSQL (`pgvector`)** | $S$ 個獨立 `pgvector/pgvector:pg17` Shard Pod（StatefulSet `replicas: S`）+ 應用層一致性雜湊路由器（`ShardedPostgresAdapter`） | 應用層並行向 $S$ 個分片執行 ANN/FTS Top-$K$ 並合併排序（Min-Heap / Score Merge） | 依 `blake2b(tenant_id) % S` 直打單一 PG Shard | 保留完整 `pgvector 0.8+`（`halfvec`、`iterative_scan`）能力，無需自編 Citus 映像；另記錄應用層路由器開銷 |
| **MongoDB (`mongot`)** | **模式 A（多 Shard Pod 應用層路由，預設可快速壓測）**：$S$ 個獨立 `mongod + mongot` StatefulSet Pod（每 Pod 合計 `4C/16G`）+ `ShardedMongoAdapter`<br>**模式 B（原生 `mongos` 分片叢集）**：若叢集已部署 ConfigRS + `mongos` + $S$ 個 Shard RS+`mongot`，可直接透過單一 `mongos` URI 接入 | 並行查詢 $S$ 個分片（模式 A）或由 `mongos` 自動 Scatter-Gather（模式 B） | 依 `tenant_id` 雜湊直打單分片（模式 A）或 Shard Key 路由（模式 B） | 每個分片皆獨立維護 `mongod` + `mongot`，完整反映多節點同步延遲與記憶體配額 |

> [!NOTE]
> **為何 PostgreSQL 採用 Multi-Shard StatefulSet + Router 而非強綁 Citus？**  
> Citus 在分散式 `ORDER BY embedding <=> $1 LIMIT K` 的 `pgvector` HNSW 下推與 `halfvec`/`iterative_scan` 支援上高度受限於特定映像版本；採用標準 `pgvector:pg17` 多分片節點搭配薄層並行路由器，能讓三家在完全一致的硬體配額與 `pgvector` 最新能力下進行最透明的效能對比，同時將「是否需要自己維護應用層分片路由器」列為架構運維成本納入最終選型評估。

---

## 3. Phase 2 分片實驗矩陣（Part S：S1 – S5）

### S1. 強擴展性測試（Strong Scaling — 固定總資料量，增加節點數）
- **設定**：固定總資料量（例如 **1M 筆**，或超過單機 RAM 的 **2M–4M 筆**），分別在 **`S = 1, 2, 4`** 個分片節點上跑完整 Ingestion (A1) + Retrieval (B1/B2/B3/B4)。
- **核心指標**：
  - **寫入加速比（Ingest Speedup）**：$\text{Docs/s}(S) / \text{Docs/s}(1)$
  - **索引建立加速比（Index Build Speedup）**：$T_{\text{index}}(1) / T_{\text{index}}(S)$
  - **查詢延遲改善**：觀察當單分片資料量縮小至完全放進 16 GiB RAM 時，p95 / p99 延遲的下降幅度
  - **吞吐擴展效率（Scaling Efficiency）**：$\eta(S) = \frac{\text{QPS}(S)}{S \times \text{QPS}(1)}$（理想值 1.0，Scatter-Gather 通常落在 0.6–0.85）

### S2. 弱擴展性測試（Weak Scaling — 固定每節點資料量，總量隨節點線性成長）
- **設定**：固定每節點承載 **1M 筆**（`1M @ 1 Shard` → `2M @ 2 Shards` → `4M @ 4 Shards`），模擬業務資料量隨時間線性成長並同步加機。
- **核心指標**：
  - p50 / p95 / p99 延遲是否維持平坦（理想接近常數，觀察 Scatter-Gather 尾延遲放大曲線）
  - 單節點平均 CPU / Memory 佔用是否保持穩定
  - 總系統 QPS 與寫入吞吐是否隨節點數近線性成長

### S3. 路由策略對比與熱點偏斜測試（Hash(`doc_id`) vs. Hash(`tenant_id`)）— **P0 重點**
在 **`S = 4` 分片**下，用同一份具 **Zipfian `tenant_id` 偏斜** 的資料集（Track 1 或 Track 2b）分別測試兩種分片鍵策略：

| 測試對照組 | 寫入分片鍵 | 無過濾查詢 | 帶 `tenant_id` 過濾查詢（B3 1% / 0.1%） | 預期現象與觀測重點 |
| :--- | :--- | :--- | :--- | :--- |
| **策略 A：`doc_id` 雜湊** | `hash(doc_id) % S` | Scatter-Gather 全 $S$ 分片 | Scatter-Gather 全 $S$ 分片 | 資料與寫入極均勻（Skew ≈ 1.0），但高併發過濾查詢仍有 $S$ 倍扇出開銷 |
| **策略 B：`tenant_id` 雜湊** | `hash(tenant_id) % S` | Scatter-Gather 全 $S$ 分片 | **Targeted Routing（僅打 1 分片）** | 租戶過濾查詢延遲驟降、QPS 近 $S$ 倍成長；**但需量化熱點大租戶造成的分片偏斜** |

- **必測偏斜指標（Skew Metrics）**：
  - `doc_skew_ratio` = $\max(\text{docs}_i) / \text{mean}(\text{docs}_i)$
  - `cpu_skew_ratio` = $\max(\text{cpu\_peak}_i) / \text{mean}(\text{cpu\_peak}_i)$
  - `mem_skew_ratio` = $\max(\text{mem\_peak}_i) / \text{mean}(\text{mem\_peak}_i)$
  - **熱點租戶壓測（Hot-Tenant Burst）**：將 50% 查詢流量集中打在最大租戶（Top-1 `tenant_id`）上，觀察策略 B 的單分片 CPU 飽和點 vs. 策略 A 的全叢集分攤表現。

### S4. 跨分片秒級可見性（Distributed Freshness under Multi-Shard Write Load）
- 在 `S = 4` 分片與持續高寫入背景負載（`200 / 500 / 1000 docs/sec` 分散寫入各分片）下執行 A3 Freshness 探針：
  - 量測 **全域 Scatter-Gather 查詢** 與 **Targeted 單分片查詢** 各自看到新寫入文件（FTS & ANN）的 p50 / p95 / p99 延遲。
  - 觀察多節點下 `mongot` 同步延遲或 ES 多分片 `refresh_interval=1s` 是否因最慢節點而拉長全域可見時間。

### S5. 跨分片檢索品質一致性（Recall & BM25 Score Drift）
- **ANN Recall 一致性**：比較 `S = 1` vs `S = 4` 在相同單分片 `effort` 與不同 `per_shard_k_multiplier`（`1.0x` vs `1.5x` vs `2.0x`）下的全局 **Recall@10**。
- **BM25 分數漂移**：比較 `S = 1` vs `S = 4`（以及 ES `query_then_fetch` vs `dfs_query_then_fetch`）的 Top-10 Overlap@10 與延遲差異。

---

## 4. 跨分片 CPU / Memory 與偏斜即時監控設計

在多節點分片環境中，單看平均值會掩蓋熱點分片瓶頸。`ResourceMonitor` 全面升級支援 **Multi-Pod / Multi-Shard 採集**：

- **K8s 標籤選擇器自動覆蓋所有分片 Pod**（例如 `vec-eval-postgres-0 .. 3`、`vec-eval-elasticsearch-0 .. 3`、`vec-eval-mongodb-0 .. 3`）。
- 每 1 秒同時紀錄：
  - **全叢集加總**：`cpu_cores_total`、`mem_gib_total`（對照總預算 `S × 4 vCPU`、`S × 16 GiB`）
  - **分片 Pod 明細**：`per_pod`（針對 MongoDB 會先將同 Pod 內的 `mongod + mongot` 合併為該分片的總消耗，再跨分片比較！）
  - **即時偏斜係數**：每個階段自動算出 `shard_cpu_skew_max_over_mean` 與 `shard_mem_skew_max_over_mean`，直接顯示於比較報表與分片熱力／長條圖中。

---

## 5. K8s Helm Charts 多分片升級規格

四套 Helm Chart 皆新增 `sharding` 設定，一鍵切換單節點（`shardCount: 1`）與多分片（`shardCount: 2 / 4`）：

- **`vec-eval-elasticsearch`**：`replicas: <S>`，當 `replicas > 1` 自動切換為原生多節點叢集模式（`cluster.initial_master_nodes` + `discovery.seed_hosts` Headless Service），`number_of_shards` 隨設定自動對齊 `S`。
- **`vec-eval-postgres`**：`replicas: <S>` + Headless Service，直接透過穩定 DNS `vec-eval-postgres-0..{S-1}` 暴露每個分片節點。
- **`vec-eval-mongodb`**：`replicas: <S>` + Headless Service，每個 StatefulSet Pod 皆為獨立 `mongod (1.5C/4G) + mongot (2.5C/12G)` 分片副本集，post-install Job 自動遍歷初始化所有 `0..{S-1}` 分片。
