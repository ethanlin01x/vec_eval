# Vector & Full-Text DB Benchmark Comparison Report

## 1. Ingestion Summary (A1 Bulk Load + CPU/Memory)

| DB (Quant) | Mode | Docs | Write (docs/s) | Index Build (s) | Storage (GiB) | Write CPU/RAM | Index CPU/RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| elasticsearch_fp32 | load_then_index | 10000 | 763 | 0.792 | 0.195 | CPU avg/max: 0.96/1.69c | RAM avg/max: 3.61/3.62 GiB (45.2%) | CPU avg/max: 0.02/0.02c | RAM avg/max: 3.63/3.63 GiB (45.4%) |
| mongodb_fp32 | load_then_index | 10000 | 5.85e+03 | 53.4 | 0.0938 | CPU avg/max: 0.96/0.96c | RAM avg/max: 0.80/0.80 GiB (10.0%) | CPU avg/max: 0.44/2.57c | RAM avg/max: 1.67/2.23 GiB (27.9%) |
| postgres_fp32 | load_then_index | 10000 | 3.42e+03 | 2.89 | 0.151 | CPU avg/max: 0.37/0.40c | RAM avg/max: 0.19/0.21 GiB (2.6%) | CPU avg/max: 2.00/3.99c | RAM avg/max: 1.27/2.23 GiB (27.9%) |

## 2. Time-to-Visibility / Freshness (A3 — 秒級即時性)

| DB (Quant) | BG Write (docs/s) | FTS p50/p95 (ms) | ANN p50/p95 (ms) | Timeouts (FTS/ANN) | CPU/RAM |
| :--- | ---: | :--- | :--- | :--- | :--- |
| elasticsearch_fp32 | 0 | 995 / 1.03e+03 | 1e+03 / 1.04e+03 | 0 / 0 | CPU avg/max: 0.36/0.53c | RAM avg/max: 3.67/3.68 GiB (46.0%) |
| elasticsearch_fp32 | 20 | 998 / 1.05e+03 | 1e+03 / 1.05e+03 | 0 / 0 | CPU avg/max: 0.41/0.52c | RAM avg/max: 3.67/3.68 GiB (46.0%) |
| mongodb_fp32 | 0 | 962 / 1.04e+03 | 991 / 1.08e+03 | 0 / 0 | CPU avg/max: 0.59/0.77c | RAM avg/max: 2.28/2.29 GiB (28.6%) |
| mongodb_fp32 | 20 | 1e+03 / 1.09e+03 | 1e+03 / 1.08e+03 | 0 / 0 | CPU avg/max: 0.73/1.66c | RAM avg/max: 2.29/2.29 GiB (28.6%) |
| postgres_fp32 | 0 | 0.846 / 1.1 | 39.3 / 43.2 | 0 / 0 | CPU avg/max: 0.28/0.28c | RAM avg/max: 0.32/0.32 GiB (4.0%) |
| postgres_fp32 | 20 | 0.82 / 1.2 | 40.1 / 47.4 | 0 / 0 | CPU avg/max: 1.00/1.00c | RAM avg/max: 0.32/0.32 GiB (4.0%) |

## 3. Pure ANN Retrieval (B1 — K=10 Recall vs Latency & CPU/RAM)

| DB (Quant) | Effort | Recall@10 | p50 (ms) | p95 (ms) | p99 (ms) | QPS | CPU/RAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| elasticsearch_fp32 | 40 | 0.975 | 3.22 | 3.77 | 4.06 | 301 | CPU avg/max: 0.73/0.73c | RAM avg/max: 3.68/3.68 GiB (46.0%) |
| elasticsearch_fp32 | 100 | 0.994 | 3.54 | 4.29 | 5.14 | 268 | CPU avg/max: 0.01/0.01c | RAM avg/max: 3.69/3.69 GiB (46.2%) |
| elasticsearch_fp32 | 200 | 0.999 | 3.88 | 4.8 | 7.89 | 246 | CPU avg/max: 0.07/0.07c | RAM avg/max: 3.69/3.69 GiB (46.2%) |
| elasticsearch_fp32 | 400 | 1 | 4.77 | 5.53 | 6.92 | 205 | CPU avg/max: 0.01/0.01c | RAM avg/max: 3.69/3.69 GiB (46.2%) |
| mongodb_fp32 | 40 | 0.969 | 6.25 | 8.51 | 9.47 | 154 | CPU avg/max: 0.68/0.68c | RAM avg/max: 2.29/2.29 GiB (28.6%) |
| mongodb_fp32 | 100 | 0.992 | 6.27 | 8.4 | 9.16 | 155 | CPU avg/max: 0.34/0.34c | RAM avg/max: 2.29/2.29 GiB (28.7%) |
| mongodb_fp32 | 200 | 0.999 | 6.13 | 8.63 | 9.85 | 153 | CPU avg/max: 0.27/0.27c | RAM avg/max: 2.29/2.29 GiB (28.7%) |
| mongodb_fp32 | 400 | 1 | 6.26 | 8.37 | 12.7 | 150 | CPU avg/max: 0.27/0.27c | RAM avg/max: 2.29/2.29 GiB (28.7%) |
| postgres_fp32 | 20 | 0.946 | 1.44 | 1.77 | 2.08 | 659 | CPU avg/max: 0.05/0.05c | RAM avg/max: 0.32/0.32 GiB (3.9%) |
| postgres_fp32 | 40 | 1 | 38.8 | 40.5 | 42 | 25.5 | CPU avg/max: 0.90/0.97c | RAM avg/max: 0.32/0.32 GiB (3.9%) |
| postgres_fp32 | 80 | 1 | 38.8 | 40.7 | 41.7 | 25.5 | CPU avg/max: 0.92/0.99c | RAM avg/max: 0.32/0.32 GiB (4.0%) |
| postgres_fp32 | 120 | 1 | 39.5 | 41.6 | 47.5 | 25 | CPU avg/max: 1.22/1.27c | RAM avg/max: 0.32/0.32 GiB (4.0%) |

## 4. Pure FTS / BM25 Retrieval (B2 — K=10 原文分層 En / Zh / Mixed)

| DB (Quant) | Stratum | Hit Rate | Avg Hits | p50 (ms) | p95 (ms) | QPS | CPU/RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| elasticsearch_fp32 | en | 0.98 | 8.81 | 1.82 | 2.19 | 553 | CPU avg/max: 0.01/0.01c | RAM avg/max: 3.70/3.70 GiB (46.2%) |
| elasticsearch_fp32 | zh | 1 | 8.8 | 1.81 | 2.4 | 527 | CPU avg/max: 0.01/0.01c | RAM avg/max: 3.70/3.70 GiB (46.2%) |
| elasticsearch_fp32 | mixed | 1 | 9.94 | 1.98 | 3.66 | 444 | CPU avg/max: 0.01/0.01c | RAM avg/max: 3.79/3.79 GiB (47.4%) |
| mongodb_fp32 | en | 0.98 | 8.81 | 6.11 | 7.63 | 166 | CPU avg/max: 0.47/0.47c | RAM avg/max: 2.29/2.29 GiB (28.6%) |
| mongodb_fp32 | zh | 1 | 8.8 | 6.02 | 6.98 | 168 | CPU avg/max: 0.31/0.31c | RAM avg/max: 2.29/2.29 GiB (28.6%) |
| mongodb_fp32 | mixed | 1 | 9.94 | 5.83 | 7.09 | 176 | CPU avg/max: 0.31/0.31c | RAM avg/max: 2.29/2.29 GiB (28.6%) |
| postgres_fp32 | en | 0.635 | 3.37 | 0.526 | 3.33 | 1.17e+03 | CPU avg/max: 0.43/0.43c | RAM avg/max: 0.32/0.32 GiB (3.9%) |
| postgres_fp32 | zh | 0.18 | 0.59 | 0.453 | 3.18 | 1.4e+03 | CPU avg/max: 0.45/0.45c | RAM avg/max: 0.32/0.32 GiB (3.9%) |
| postgres_fp32 | mixed | 0.02 | 0.03 | 0.468 | 2.9 | 1.35e+03 | CPU avg/max: 0.41/0.41c | RAM avg/max: 0.32/0.32 GiB (3.9%) |

## 5. Metadata Filtered ANN (B3 — Selectivity 50% -> 0.1%)

| DB (Quant) | Selectivity | Recall@10 | Underfill Rate | p95 (ms) | QPS | CPU/RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| elasticsearch_fp32 | filter_50 | 1 | 0 | 5.43 | 200 | CPU avg/max: 0.02/0.02c | RAM avg/max: 3.81/3.81 GiB (47.6%) |
| elasticsearch_fp32 | filter_10 | 1 | 0 | 4.25 | 257 | CPU avg/max: 0.02/0.02c | RAM avg/max: 3.82/3.82 GiB (47.7%) |
| elasticsearch_fp32 | filter_1 | 1 | 0 | 2.91 | 400 | CPU avg/max: 0.02/0.02c | RAM avg/max: 3.82/3.82 GiB (47.7%) |
| elasticsearch_fp32 | filter_0_1 | 1 | 0 | 2.7 | 406 | CPU avg/max: 0.01/0.01c | RAM avg/max: 3.83/3.83 GiB (47.8%) |
| mongodb_fp32 | filter_50 | 1 | 0 | 9.49 | 138 | CPU avg/max: 0.46/0.46c | RAM avg/max: 2.30/2.30 GiB (28.8%) |
| mongodb_fp32 | filter_10 | 1 | 0 | 7.49 | 152 | CPU avg/max: 0.21/0.21c | RAM avg/max: 2.31/2.31 GiB (28.9%) |
| mongodb_fp32 | filter_1 | 1 | 0 | 7.4 | 160 | CPU avg/max: 0.35/0.35c | RAM avg/max: 2.31/2.31 GiB (28.9%) |
| mongodb_fp32 | filter_0_1 | 1 | 0 | 7.96 | 155 | CPU avg/max: 0.48/0.48c | RAM avg/max: 2.31/2.31 GiB (28.9%) |
| postgres_fp32 | filter_50 | 1 | 0 | 24.7 | 41.5 | CPU avg/max: 1.26/1.26c | RAM avg/max: 0.32/0.32 GiB (4.0%) |
| postgres_fp32 | filter_10 | 1 | 0 | 6.12 | 166 | CPU avg/max: 0.21/0.21c | RAM avg/max: 0.31/0.31 GiB (3.9%) |
| postgres_fp32 | filter_1 | 1 | 0 | 2.39 | 631 | CPU avg/max: 0.00/0.00c | RAM avg/max: 0.31/0.31 GiB (3.9%) |
| postgres_fp32 | filter_0_1 | 1 | 0 | 2 | 751 | CPU avg/max: 0.01/0.01c | RAM avg/max: 0.31/0.31 GiB (3.9%) |

## 6. Concurrent Requests Response (B4 — Closed-Loop Sustained Load)

| DB (Quant) | Workload | Concurrency | QPS | p50 (ms) | p95 (ms) | p99 (ms) | Error % | SLA <100ms | CPU/RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| elasticsearch_fp32 | ANN | 1 | 300 | 3.28 | 3.87 | 4.66 | 0.00% | 100.0% | CPU avg/max: 0.84/0.89c | RAM avg/max: 3.83/3.83 GiB (47.8%) |
| elasticsearch_fp32 | ANN | 4 | 902 | 4.29 | 5.96 | 6.8 | 0.00% | 100.0% | CPU avg/max: 2.19/2.30c | RAM avg/max: 3.77/3.83 GiB (47.9%) |
| elasticsearch_fp32 | ANN | 8 | 1.3e+03 | 5.78 | 9.28 | 10.9 | 0.00% | 100.0% | CPU avg/max: 2.94/3.04c | RAM avg/max: 3.75/3.75 GiB (46.9%) |
| elasticsearch_fp32 | ANN | 16 | 1.46e+03 | 10.4 | 18 | 22.6 | 0.00% | 100.0% | CPU avg/max: 3.25/3.34c | RAM avg/max: 3.75/3.75 GiB (46.9%) |
| elasticsearch_fp32 | FTS | 1 | 697 | 1.38 | 1.75 | 1.94 | 0.00% | 100.0% | CPU avg/max: 0.95/1.01c | RAM avg/max: 3.83/3.83 GiB (47.9%) |
| elasticsearch_fp32 | FTS | 4 | 2.28e+03 | 1.66 | 2.44 | 2.89 | 0.00% | 100.0% | CPU avg/max: 2.11/2.17c | RAM avg/max: 3.75/3.75 GiB (46.9%) |
| elasticsearch_fp32 | FTS | 8 | 3.34e+03 | 2.25 | 3.65 | 4.47 | 0.00% | 100.0% | CPU avg/max: 3.05/3.13c | RAM avg/max: 3.75/3.75 GiB (46.9%) |
| elasticsearch_fp32 | FTS | 16 | 3.69e+03 | 4.06 | 7.08 | 9.25 | 0.00% | 100.0% | CPU avg/max: 3.40/3.48c | RAM avg/max: 3.77/3.80 GiB (47.5%) |
| elasticsearch_fp32 | ANN+Filter(1%) | 1 | 500 | 1.93 | 2.33 | 2.65 | 0.00% | 100.0% | CPU avg/max: 0.64/0.66c | RAM avg/max: 3.83/3.83 GiB (47.9%) |
| elasticsearch_fp32 | ANN+Filter(1%) | 4 | 1.28e+03 | 2.97 | 4.61 | 5.25 | 0.00% | 100.0% | CPU avg/max: 1.46/1.53c | RAM avg/max: 3.75/3.75 GiB (46.9%) |
| elasticsearch_fp32 | ANN+Filter(1%) | 8 | 1.59e+03 | 4.75 | 7.92 | 9.81 | 0.00% | 100.0% | CPU avg/max: 1.75/1.79c | RAM avg/max: 3.75/3.75 GiB (46.9%) |
| elasticsearch_fp32 | ANN+Filter(1%) | 16 | 1.64e+03 | 9.2 | 17.1 | 21.3 | 0.00% | 100.0% | CPU avg/max: 1.82/1.86c | RAM avg/max: 3.82/3.82 GiB (47.8%) |
| mongodb_fp32 | ANN | 1 | 142 | 6.66 | 9.66 | 10.1 | 0.00% | 100.0% | CPU avg/max: 0.53/0.55c | RAM avg/max: 2.31/2.31 GiB (28.9%) |
| mongodb_fp32 | ANN | 4 | 617 | 6.28 | 8.44 | 9.93 | 0.00% | 100.0% | CPU avg/max: 1.62/1.69c | RAM avg/max: 2.31/2.31 GiB (28.9%) |
| mongodb_fp32 | ANN | 8 | 1.16e+03 | 6.59 | 9.65 | 11.7 | 0.00% | 100.0% | CPU avg/max: 2.17/2.26c | RAM avg/max: 2.32/2.32 GiB (29.0%) |
| mongodb_fp32 | ANN | 16 | 2.01e+03 | 7.11 | 12.9 | 22.3 | 0.00% | 100.0% | CPU avg/max: 2.43/3.87c | RAM avg/max: 2.32/2.32 GiB (29.1%) |
| mongodb_fp32 | FTS | 1 | 167 | 6.01 | 7.62 | 9.04 | 0.00% | 100.0% | CPU avg/max: 0.72/0.86c | RAM avg/max: 2.31/2.31 GiB (28.9%) |
| mongodb_fp32 | FTS | 4 | 576 | 6.25 | 11.4 | 12.3 | 0.00% | 100.0% | CPU avg/max: 1.08/1.20c | RAM avg/max: 2.32/2.32 GiB (29.0%) |
| mongodb_fp32 | FTS | 8 | 930 | 8.33 | 12.6 | 15.3 | 0.00% | 100.0% | CPU avg/max: 1.35/1.40c | RAM avg/max: 2.33/2.33 GiB (29.1%) |
| mongodb_fp32 | FTS | 16 | 1.74e+03 | 8.74 | 13.6 | 21.7 | 0.00% | 100.0% | CPU avg/max: 1.62/1.65c | RAM avg/max: 2.33/2.33 GiB (29.1%) |
| mongodb_fp32 | ANN+Filter(1%) | 1 | 147 | 6.34 | 9.27 | 9.96 | 0.00% | 100.0% | CPU avg/max: 0.49/0.74c | RAM avg/max: 2.36/2.45 GiB (30.6%) |
| mongodb_fp32 | ANN+Filter(1%) | 4 | 641 | 6.2 | 7.88 | 9.24 | 0.00% | 100.0% | CPU avg/max: 0.88/1.10c | RAM avg/max: 2.32/2.32 GiB (29.0%) |
| mongodb_fp32 | ANN+Filter(1%) | 8 | 1.3e+03 | 6.02 | 8.2 | 11.6 | 0.00% | 100.0% | CPU avg/max: 1.25/1.61c | RAM avg/max: 2.32/2.33 GiB (29.1%) |
| mongodb_fp32 | ANN+Filter(1%) | 16 | 2.44e+03 | 5.3 | 15.3 | 32.4 | 0.00% | 100.0% | CPU avg/max: 2.68/2.69c | RAM avg/max: 2.33/2.33 GiB (29.2%) |
| postgres_fp32 | ANN | 1 | 25.6 | 38.8 | 40 | 41.1 | 0.00% | 100.0% | CPU avg/max: 0.95/0.97c | RAM avg/max: 0.31/0.32 GiB (4.0%) |
| postgres_fp32 | ANN | 4 | 81.2 | 49 | 56.7 | 58.7 | 0.00% | 100.0% | CPU avg/max: 3.56/3.60c | RAM avg/max: 0.32/0.32 GiB (4.0%) |
| postgres_fp32 | ANN | 8 | 70.1 | 106 | 160 | 283 | 0.00% | 19.8% | CPU avg/max: 4.00/4.04c | RAM avg/max: 0.33/0.33 GiB (4.1%) |
| postgres_fp32 | ANN | 16 | 52.8 | 309 | 404 | 479 | 0.00% | 1.2% | CPU avg/max: 3.98/3.98c | RAM avg/max: 0.34/0.34 GiB (4.2%) |
| postgres_fp32 | FTS | 1 | 2.57e+03 | 0.383 | 0.441 | 0.512 | 0.00% | 100.0% | CPU avg/max: 0.28/0.30c | RAM avg/max: 0.32/0.32 GiB (4.0%) |
| postgres_fp32 | FTS | 4 | 5.4e+03 | 0.725 | 0.994 | 1.15 | 0.00% | 100.0% | CPU avg/max: 0.80/0.80c | RAM avg/max: 0.32/0.32 GiB (4.0%) |
| postgres_fp32 | FTS | 8 | 5.64e+03 | 1.39 | 2.09 | 2.46 | 0.00% | 100.0% | CPU avg/max: 0.94/0.97c | RAM avg/max: 0.33/0.33 GiB (4.1%) |
| postgres_fp32 | FTS | 16 | 3.8e+03 | 4.08 | 6.38 | 7.68 | 0.00% | 100.0% | CPU avg/max: 0.69/0.72c | RAM avg/max: 0.34/0.34 GiB (4.3%) |
| postgres_fp32 | ANN+Filter(1%) | 1 | 696 | 1.41 | 1.61 | 1.87 | 0.00% | 100.0% | CPU avg/max: 0.41/0.42c | RAM avg/max: 0.32/0.32 GiB (4.0%) |
| postgres_fp32 | ANN+Filter(1%) | 4 | 1.23e+03 | 3.21 | 4.48 | 5.33 | 0.00% | 100.0% | CPU avg/max: 0.84/0.85c | RAM avg/max: 0.32/0.32 GiB (4.0%) |
| postgres_fp32 | ANN+Filter(1%) | 8 | 1.64e+03 | 4.68 | 7.29 | 8.81 | 0.00% | 100.0% | CPU avg/max: 1.28/1.32c | RAM avg/max: 0.32/0.32 GiB (4.0%) |
| postgres_fp32 | ANN+Filter(1%) | 16 | 1.52e+03 | 10.3 | 14.6 | 16.7 | 0.00% | 100.0% | CPU avg/max: 1.33/1.35c | RAM avg/max: 0.34/0.34 GiB (4.3%) |

## 7. Open-Loop Target-QPS Saturation (B4 — Avoiding Coordinated Omission)

| DB (Quant) | Target QPS | Achieved QPS | E2E p95 (ms) | E2E p99 (ms) | Service p95 (ms) | Err/Drop % | SLA <100ms | CPU/RAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| elasticsearch_fp32 | 10 | 10.1 | 29.8 | 33.6 | 25.1 | 0.00% | 100.0% | CPU avg/max: 0.14/0.18c | RAM avg/max: 3.83/3.83 GiB (47.8%) |
| elasticsearch_fp32 | 50 | 50.1 | 13.7 | 14.9 | 9.43 | 0.00% | 100.0% | CPU avg/max: 0.28/0.31c | RAM avg/max: 3.83/3.83 GiB (47.8%) |
| elasticsearch_fp32 | 100 | 100 | 8.88 | 9.69 | 6.99 | 0.00% | 100.0% | CPU avg/max: 0.39/0.43c | RAM avg/max: 3.83/3.83 GiB (47.8%) |
| mongodb_fp32 | 10 | 10.1 | 31.2 | 36.8 | 27 | 0.00% | 100.0% | CPU avg/max: 0.21/0.24c | RAM avg/max: 2.33/2.33 GiB (29.2%) |
| mongodb_fp32 | 50 | 50.1 | 19.4 | 22.3 | 15.5 | 0.00% | 100.0% | CPU avg/max: 0.39/0.39c | RAM avg/max: 2.34/2.34 GiB (29.2%) |
| mongodb_fp32 | 100 | 100 | 12.7 | 14.3 | 11 | 0.00% | 100.0% | CPU avg/max: 0.42/0.48c | RAM avg/max: 2.34/2.34 GiB (29.2%) |
| postgres_fp32 | 10 | 10.1 | 48.9 | 52.5 | 44.5 | 0.00% | 100.0% | CPU avg/max: 0.41/0.43c | RAM avg/max: 0.34/0.34 GiB (4.3%) |
| postgres_fp32 | 50 | 49.8 | 54.1 | 55.8 | 49.9 | 0.00% | 100.0% | CPU avg/max: 2.00/2.03c | RAM avg/max: 0.34/0.34 GiB (4.3%) |
| postgres_fp32 | 100 | 52.8 | 5.62e+03 | 6.56e+03 | 3.96e+03 | 8.83% | 4.4% | CPU avg/max: 3.96/4.00c | RAM avg/max: 0.41/0.42 GiB (5.3%) |

## 8. Charts

![ANN Pareto](charts/ann_pareto.png)
![Filtered Selectivity](charts/filtered_selectivity.png)
![Concurrent Requests Response](charts/concurrency_response.png)
![Resource Peaks](charts/resource_peaks.png)
