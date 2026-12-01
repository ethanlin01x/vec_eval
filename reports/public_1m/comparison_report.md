# Vector & Full-Text DB Benchmark Comparison Report

## 1. Ingestion Summary (A1 Bulk Load + CPU/Memory)

| DB (Quant) | Mode | Docs | Write (docs/s) | Index Build (s) | Storage (GiB) | Write CPU/RAM | Index CPU/RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| elasticsearch_fp32 | load_then_index | 1000000 | 1.7e+03 | 0.434 | 30.6 | CPU avg/max: 1.64/4.23c | RAM avg/max: 5.52/8.70 GiB (72.5%) | CPU avg/max: 1.03/1.03c | RAM avg/max: 6.19/6.19 GiB (51.6%) |
| mongodb_fp32 | load_then_index | 1000000 | 5.44e+03 | 562 | 9.33 | CPU avg/max: 0.73/1.21c | RAM avg/max: 2.50/2.88 GiB (24.0%) | CPU avg/max: 2.37/3.56c | RAM avg/max: 4.77/5.42 GiB (45.2%) |
| postgres_fp32 | load_then_index | 1000000 | 3.53e+03 | 990 | 13.6 | CPU avg/max: 0.42/0.81c | RAM avg/max: 2.39/3.19 GiB (26.6%) | CPU avg/max: 3.82/4.96c | RAM avg/max: 6.99/7.58 GiB (63.2%) |

## 2. Time-to-Visibility / Freshness (A3 — 秒級即時性)

| DB (Quant) | BG Write (docs/s) | FTS p50/p95 (ms) | ANN p50/p95 (ms) | Timeouts (FTS/ANN) | CPU/RAM |
| :--- | ---: | :--- | :--- | :--- | :--- |
| elasticsearch_fp32 | 0 | 979 / 2.8e+03 | 979 / 2.83e+03 | 0 / 0 | CPU avg/max: 3.73/5.41c | RAM avg/max: 7.75/8.43 GiB (70.2%) |
| elasticsearch_fp32 | 50 | 991 / 1.08e+03 | 1.01e+03 / 1.3e+03 | 0 / 0 | CPU avg/max: 2.82/3.37c | RAM avg/max: 7.37/8.66 GiB (72.1%) |
| mongodb_fp32 | 0 | 916 / 952 | 996 / 1.02e+03 | 0 / 0 | CPU avg/max: 1.07/2.02c | RAM avg/max: 5.10/5.10 GiB (42.5%) |
| mongodb_fp32 | 50 | 915 / 984 | 1e+03 / 1.07e+03 | 0 / 0 | CPU avg/max: 0.85/1.27c | RAM avg/max: 5.10/5.10 GiB (42.5%) |
| postgres_fp32 | 0 | 0.917 / 2.01 | 7.16 / 12.7 | 0 / 0 | CPU avg/max: 0.13/0.13c | RAM avg/max: 3.17/3.17 GiB (26.4%) |
| postgres_fp32 | 50 | 0.969 / 1.11 | 8.2 / 11.6 | 0 / 2 | CPU avg/max: 0.68/0.93c | RAM avg/max: 3.19/3.67 GiB (30.6%) |

## 3. Pure ANN Retrieval (B1 — K=10 Recall vs Latency & CPU/RAM)

| DB (Quant) | Effort | Recall@10 | p50 (ms) | p95 (ms) | p99 (ms) | QPS | CPU/RAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| elasticsearch_fp32 | 40 | 0.928 | 161 | 1.05e+03 | 2.09e+03 | 3.77 | CPU avg/max: 3.85/4.48c | RAM avg/max: 8.55/11.95 GiB (99.6%) |
| elasticsearch_fp32 | 100 | 0.943 | 164 | 793 | 1.59e+03 | 4.02 | CPU avg/max: 3.75/4.60c | RAM avg/max: 8.90/11.89 GiB (99.1%) |
| elasticsearch_fp32 | 200 | 0.97 | 88.8 | 481 | 951 | 7.14 | CPU avg/max: 2.87/4.18c | RAM avg/max: 7.55/11.89 GiB (99.1%) |
| elasticsearch_fp32 | 400 | 0.981 | 29.9 | 79.8 | 100 | 28.8 | CPU avg/max: 2.56/2.89c | RAM avg/max: 6.63/6.83 GiB (56.9%) |
| mongodb_fp32 | 40 | 0.883 | 22.2 | 33.7 | 37.5 | 45.9 | CPU avg/max: 1.60/1.61c | RAM avg/max: 5.08/5.08 GiB (42.3%) |
| mongodb_fp32 | 100 | 0.921 | 12.4 | 19.2 | 25.1 | 76.8 | CPU avg/max: 1.27/1.27c | RAM avg/max: 5.08/5.08 GiB (42.3%) |
| mongodb_fp32 | 200 | 0.965 | 12.8 | 26 | 38.8 | 66.9 | CPU avg/max: 1.25/1.57c | RAM avg/max: 5.08/5.08 GiB (42.3%) |
| mongodb_fp32 | 400 | 0.985 | 14.1 | 23.4 | 30 | 66.1 | CPU avg/max: 1.19/1.84c | RAM avg/max: 5.08/5.08 GiB (42.3%) |
| postgres_fp32 | 20 | 0.892 | 6.16 | 13.8 | 20.8 | 151 | CPU avg/max: 0.86/0.86c | RAM avg/max: 3.19/3.19 GiB (26.6%) |
| postgres_fp32 | 40 | 0.923 | 2.71 | 6.82 | 19.7 | 287 | CPU avg/max: 0.10/0.10c | RAM avg/max: 3.18/3.18 GiB (26.5%) |
| postgres_fp32 | 80 | 0.96 | 4.52 | 12.5 | 25.7 | 176 | CPU avg/max: 0.20/0.20c | RAM avg/max: 3.18/3.18 GiB (26.5%) |
| postgres_fp32 | 160 | 0.97 | 10.1 | 20.3 | 26.1 | 91 | CPU avg/max: 0.94/0.94c | RAM avg/max: 3.18/3.18 GiB (26.5%) |

## 4. Pure FTS / BM25 Retrieval (B2 — K=10 原文分層 En / Zh / Mixed)

| DB (Quant) | Stratum | Hit Rate | Avg Hits | p50 (ms) | p95 (ms) | QPS | CPU/RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| elasticsearch_fp32 | en | 0.985 | 9.85 | 22 | 54.6 | 39.6 | CPU avg/max: 1.91/2.32c | RAM avg/max: 10.04/11.96 GiB (99.7%) |
| elasticsearch_fp32 | zh | 1 | 10 | 23.9 | 71.2 | 32 | CPU avg/max: 1.49/2.20c | RAM avg/max: 7.06/7.33 GiB (61.1%) |
| elasticsearch_fp32 | mixed | 1 | 10 | 5.82 | 23.4 | 101 | CPU avg/max: 1.57/1.57c | RAM avg/max: 7.70/7.70 GiB (64.2%) |
| mongodb_fp32 | en | 0.985 | 9.85 | 11.8 | 14.6 | 89.6 | CPU avg/max: 0.98/0.98c | RAM avg/max: 5.18/5.18 GiB (43.2%) |
| mongodb_fp32 | zh | 1 | 10 | 11.3 | 16.4 | 89.9 | CPU avg/max: 0.82/0.82c | RAM avg/max: 5.20/5.20 GiB (43.3%) |
| mongodb_fp32 | mixed | 1 | 10 | 7.18 | 11.8 | 110 | CPU avg/max: 0.94/0.94c | RAM avg/max: 5.39/5.39 GiB (44.9%) |
| postgres_fp32 | en | 0.75 | 7 | 2.46 | 129 | 33.6 | CPU avg/max: 1.27/1.74c | RAM avg/max: 3.18/3.19 GiB (26.6%) |
| postgres_fp32 | zh | 0.23 | 2.3 | 0.933 | 2.37 | 828 | CPU avg/max: 0.12/0.12c | RAM avg/max: 3.19/3.19 GiB (26.6%) |
| postgres_fp32 | mixed | 0.035 | 0.28 | 1.39 | 2.22 | 638 | CPU avg/max: 0.16/0.16c | RAM avg/max: 3.19/3.19 GiB (26.6%) |

## 5. Metadata Filtered ANN (B3 — Selectivity 50% -> 0.1%)

| DB (Quant) | Selectivity | Recall@10 | Underfill Rate | p95 (ms) | QPS | CPU/RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| elasticsearch_fp32 | filter_50 | 0.973 | 0 | 188 | 8.42 | CPU avg/max: 3.06/5.90c | RAM avg/max: 8.72/9.87 GiB (82.2%) |
| elasticsearch_fp32 | filter_10 | 0.997 | 0 | 170 | 11.6 | CPU avg/max: 3.08/3.36c | RAM avg/max: 7.12/10.50 GiB (87.5%) |
| elasticsearch_fp32 | filter_1 | 1 | 0 | 233 | 9.76 | CPU avg/max: 2.75/3.08c | RAM avg/max: 10.13/10.79 GiB (89.9%) |
| elasticsearch_fp32 | filter_0_1 | 1 | 0 | 34.9 | 87.1 | CPU avg/max: 2.18/2.18c | RAM avg/max: 5.97/5.97 GiB (49.8%) |
| mongodb_fp32 | filter_50 | 0.993 | 0 | 71 | 34.9 | CPU avg/max: 1.69/2.56c | RAM avg/max: 5.21/5.27 GiB (44.0%) |
| mongodb_fp32 | filter_10 | 1 | 0 | 35 | 47.5 | CPU avg/max: 1.82/2.17c | RAM avg/max: 5.30/5.30 GiB (44.2%) |
| mongodb_fp32 | filter_1 | 1 | 0 | 16.8 | 76.7 | CPU avg/max: 1.27/1.27c | RAM avg/max: 5.45/5.45 GiB (45.5%) |
| mongodb_fp32 | filter_0_1 | 1 | 0 | 11 | 124 | CPU avg/max: 0.74/0.74c | RAM avg/max: 5.30/5.30 GiB (44.2%) |
| postgres_fp32 | filter_50 | 0.957 | 0 | 3.28 | 440 | CPU avg/max: 0.11/0.11c | RAM avg/max: 3.19/3.19 GiB (26.6%) |
| postgres_fp32 | filter_10 | 0.951 | 0 | 7.54 | 240 | CPU avg/max: 0.10/0.10c | RAM avg/max: 3.19/3.19 GiB (26.6%) |
| postgres_fp32 | filter_1 | 0.997 | 0 | 89.2 | 11.8 | CPU avg/max: 1.03/1.05c | RAM avg/max: 3.18/3.19 GiB (26.6%) |
| postgres_fp32 | filter_0_1 | 1 | 0 | 5.23 | 236 | CPU avg/max: 0.11/0.11c | RAM avg/max: 3.18/3.18 GiB (26.5%) |

## 6. Concurrent Requests Response (B4 — Closed-Loop Sustained Load)

| DB (Quant) | Workload | Concurrency | QPS | p50 (ms) | p95 (ms) | p99 (ms) | Error % | SLA <100ms | CPU/RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| elasticsearch_fp32 | ANN | 1 | 11.5 | 60.4 | 125 | 798 | 0.00% | 89.1% | CPU avg/max: 2.80/3.32c | RAM avg/max: 7.29/7.72 GiB (64.3%) |
| elasticsearch_fp32 | ANN | 4 | 42.8 | 78.6 | 251 | 330 | 0.00% | 66.8% | CPU avg/max: 4.24/4.78c | RAM avg/max: 9.96/10.16 GiB (84.7%) |
| elasticsearch_fp32 | ANN | 8 | 139 | 28.5 | 158 | 323 | 0.00% | 89.1% | CPU avg/max: 4.00/4.32c | RAM avg/max: 6.29/6.92 GiB (57.6%) |
| elasticsearch_fp32 | ANN | 16 | 378 | 29.8 | 77.4 | 86.3 | 0.00% | 99.9% | CPU avg/max: 3.90/4.02c | RAM avg/max: 6.63/6.63 GiB (55.3%) |
| elasticsearch_fp32 | ANN | 32 | 354 | 93.2 | 152 | 205 | 0.00% | 68.5% | CPU avg/max: 3.88/4.07c | RAM avg/max: 5.11/5.11 GiB (42.6%) |
| elasticsearch_fp32 | FTS | 1 | 45.1 | 16.9 | 53.9 | 69 | 0.00% | 99.7% | CPU avg/max: 2.19/2.28c | RAM avg/max: 8.75/9.23 GiB (76.9%) |
| elasticsearch_fp32 | FTS | 4 | 599 | 4.25 | 24.3 | 44.1 | 0.00% | 100.0% | CPU avg/max: 3.82/4.02c | RAM avg/max: 7.79/10.18 GiB (84.8%) |
| elasticsearch_fp32 | FTS | 8 | 1.4e+03 | 3.71 | 23.1 | 39.7 | 0.00% | 100.0% | CPU avg/max: 3.91/4.06c | RAM avg/max: 6.39/6.39 GiB (53.3%) |
| elasticsearch_fp32 | FTS | 16 | 1.46e+03 | 6.99 | 37.6 | 73.2 | 0.00% | 99.6% | CPU avg/max: 3.91/4.96c | RAM avg/max: 5.33/6.70 GiB (55.8%) |
| elasticsearch_fp32 | FTS | 32 | 1.8e+03 | 12.4 | 50.1 | 56.6 | 0.00% | 100.0% | CPU avg/max: 3.85/4.00c | RAM avg/max: 5.11/5.11 GiB (42.6%) |
| elasticsearch_fp32 | ANN+Filter(1%) | 1 | 6.85 | 130 | 256 | 371 | 0.00% | 25.4% | CPU avg/max: 2.87/3.11c | RAM avg/max: 9.36/9.46 GiB (78.9%) |
| elasticsearch_fp32 | ANN+Filter(1%) | 4 | 15 | 201 | 627 | 1.68e+03 | 0.00% | 13.1% | CPU avg/max: 4.13/4.34c | RAM avg/max: 5.88/6.54 GiB (54.5%) |
| elasticsearch_fp32 | ANN+Filter(1%) | 8 | 155 | 45 | 105 | 185 | 0.00% | 94.2% | CPU avg/max: 3.94/4.35c | RAM avg/max: 6.61/6.63 GiB (55.3%) |
| elasticsearch_fp32 | ANN+Filter(1%) | 16 | 150 | 90.8 | 191 | 598 | 0.00% | 61.9% | CPU avg/max: 3.86/4.03c | RAM avg/max: 4.93/4.94 GiB (41.2%) |
| elasticsearch_fp32 | ANN+Filter(1%) | 32 | 194 | 166 | 264 | 287 | 0.00% | 2.1% | CPU avg/max: 3.91/4.00c | RAM avg/max: 5.11/5.11 GiB (42.6%) |
| mongodb_fp32 | ANN | 1 | 111 | 8.94 | 12 | 14 | 0.00% | 100.0% | CPU avg/max: 0.88/1.09c | RAM avg/max: 5.31/5.31 GiB (44.3%) |
| mongodb_fp32 | ANN | 4 | 341 | 8.91 | 18.5 | 93.3 | 0.00% | 99.4% | CPU avg/max: 2.44/2.91c | RAM avg/max: 5.21/5.21 GiB (43.4%) |
| mongodb_fp32 | ANN | 8 | 592 | 9.38 | 32.8 | 103 | 0.00% | 98.9% | CPU avg/max: 2.91/3.09c | RAM avg/max: 5.20/5.21 GiB (43.5%) |
| mongodb_fp32 | ANN | 16 | 576 | 13 | 71.8 | 182 | 0.00% | 97.4% | CPU avg/max: 3.05/3.14c | RAM avg/max: 5.21/5.21 GiB (43.5%) |
| mongodb_fp32 | ANN | 32 | 449 | 67.8 | 209 | 518 | 0.00% | 91.3% | CPU avg/max: 2.99/3.22c | RAM avg/max: 5.23/5.25 GiB (43.7%) |
| mongodb_fp32 | FTS | 1 | 134 | 7.31 | 9.86 | 12 | 0.00% | 100.0% | CPU avg/max: 0.70/1.00c | RAM avg/max: 5.30/5.50 GiB (45.8%) |
| mongodb_fp32 | FTS | 4 | 450 | 8.55 | 13 | 15.7 | 0.00% | 100.0% | CPU avg/max: 1.09/1.10c | RAM avg/max: 5.21/5.21 GiB (43.4%) |
| mongodb_fp32 | FTS | 8 | 814 | 9.57 | 14.3 | 18 | 0.00% | 100.0% | CPU avg/max: 1.56/1.65c | RAM avg/max: 5.20/5.21 GiB (43.4%) |
| mongodb_fp32 | FTS | 16 | 1.58e+03 | 9.73 | 15 | 17.5 | 0.00% | 100.0% | CPU avg/max: 2.25/2.35c | RAM avg/max: 5.22/5.22 GiB (43.5%) |
| mongodb_fp32 | FTS | 32 | 2.22e+03 | 12 | 29.9 | 55.3 | 0.00% | 100.0% | CPU avg/max: 3.24/3.32c | RAM avg/max: 5.12/5.12 GiB (42.6%) |
| mongodb_fp32 | ANN+Filter(1%) | 1 | 112 | 9.07 | 10.7 | 11.4 | 0.00% | 100.0% | CPU avg/max: 0.95/1.14c | RAM avg/max: 5.20/5.21 GiB (43.4%) |
| mongodb_fp32 | ANN+Filter(1%) | 4 | 415 | 9.54 | 12.4 | 14 | 0.00% | 100.0% | CPU avg/max: 2.52/2.70c | RAM avg/max: 5.21/5.21 GiB (43.4%) |
| mongodb_fp32 | ANN+Filter(1%) | 8 | 493 | 11 | 48.3 | 54.7 | 0.00% | 100.0% | CPU avg/max: 3.09/3.34c | RAM avg/max: 5.21/5.21 GiB (43.4%) |
| mongodb_fp32 | ANN+Filter(1%) | 16 | 474 | 17.3 | 77.3 | 82.7 | 0.00% | 100.0% | CPU avg/max: 2.95/3.03c | RAM avg/max: 5.22/5.22 GiB (43.5%) |
| mongodb_fp32 | ANN+Filter(1%) | 32 | 450 | 86.9 | 102 | 110 | 0.00% | 91.8% | CPU avg/max: 3.05/3.12c | RAM avg/max: 5.16/5.25 GiB (43.8%) |
| postgres_fp32 | ANN | 1 | 586 | 1.59 | 2.34 | 3.09 | 0.00% | 100.0% | CPU avg/max: 0.58/0.61c | RAM avg/max: 3.18/3.18 GiB (26.5%) |
| postgres_fp32 | ANN | 4 | 1.12e+03 | 3.42 | 5.58 | 6.85 | 0.00% | 100.0% | CPU avg/max: 1.18/1.22c | RAM avg/max: 3.18/3.19 GiB (26.5%) |
| postgres_fp32 | ANN | 8 | 1.83e+03 | 4.2 | 6.57 | 8.01 | 0.00% | 100.0% | CPU avg/max: 2.05/2.13c | RAM avg/max: 3.20/3.20 GiB (26.6%) |
| postgres_fp32 | ANN | 16 | 1.73e+03 | 9.1 | 13.1 | 15.1 | 0.00% | 100.0% | CPU avg/max: 2.11/2.27c | RAM avg/max: 3.21/3.21 GiB (26.8%) |
| postgres_fp32 | ANN | 32 | 1.68e+03 | 18.6 | 27.8 | 32.3 | 0.00% | 100.0% | CPU avg/max: 2.10/2.21c | RAM avg/max: 3.24/3.24 GiB (27.0%) |
| postgres_fp32 | FTS | 1 | 718 | 1.34 | 1.8 | 3.11 | 0.00% | 100.0% | CPU avg/max: 0.74/0.80c | RAM avg/max: 3.18/3.18 GiB (26.5%) |
| postgres_fp32 | FTS | 4 | 1.64e+03 | 2.29 | 4.13 | 5.4 | 0.00% | 100.0% | CPU avg/max: 1.82/1.87c | RAM avg/max: 3.19/3.19 GiB (26.6%) |
| postgres_fp32 | FTS | 8 | 3.13e+03 | 2.41 | 4.1 | 5.46 | 0.00% | 100.0% | CPU avg/max: 3.53/3.66c | RAM avg/max: 3.20/3.20 GiB (26.6%) |
| postgres_fp32 | FTS | 16 | 3.03e+03 | 3.57 | 21.6 | 41.6 | 0.00% | 100.0% | CPU avg/max: 3.84/4.00c | RAM avg/max: 3.21/3.21 GiB (26.8%) |
| postgres_fp32 | FTS | 32 | 2.74e+03 | 6.97 | 51.4 | 61 | 0.00% | 100.0% | CPU avg/max: 3.90/4.03c | RAM avg/max: 3.25/3.25 GiB (27.1%) |
| postgres_fp32 | ANN+Filter(1%) | 1 | 14 | 70.9 | 75.2 | 76.3 | 0.00% | 100.0% | CPU avg/max: 0.95/0.98c | RAM avg/max: 3.18/3.18 GiB (26.5%) |
| postgres_fp32 | ANN+Filter(1%) | 4 | 46.8 | 86.6 | 92.6 | 95.1 | 0.00% | 99.2% | CPU avg/max: 3.64/3.86c | RAM avg/max: 3.19/3.19 GiB (26.6%) |
| postgres_fp32 | ANN+Filter(1%) | 8 | 48.1 | 181 | 203 | 231 | 0.00% | 6.5% | CPU avg/max: 3.88/4.03c | RAM avg/max: 3.20/3.20 GiB (26.6%) |
| postgres_fp32 | ANN+Filter(1%) | 16 | 47.3 | 359 | 513 | 605 | 0.00% | 7.5% | CPU avg/max: 3.94/3.99c | RAM avg/max: 3.21/3.21 GiB (26.8%) |
| postgres_fp32 | ANN+Filter(1%) | 32 | 51.7 | 600 | 1.23e+03 | 1.91e+03 | 0.00% | 7.4% | CPU avg/max: 3.96/3.98c | RAM avg/max: 3.25/3.25 GiB (27.1%) |

## 7. Open-Loop Target-QPS Saturation (B4 — Avoiding Coordinated Omission)

| DB (Quant) | Target QPS | Achieved QPS | E2E p95 (ms) | E2E p99 (ms) | Service p95 (ms) | Err/Drop % | SLA <100ms | CPU/RAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| elasticsearch_fp32 | 20 | 20.1 | 34.1 | 150 | 27.5 | 0.00% | 98.1% | CPU avg/max: 0.67/0.76c | RAM avg/max: 5.04/5.12 GiB (42.6%) |
| elasticsearch_fp32 | 50 | 50 | 25.2 | 32.2 | 18.3 | 0.00% | 100.0% | CPU avg/max: 1.06/1.47c | RAM avg/max: 5.06/5.08 GiB (42.3%) |
| elasticsearch_fp32 | 100 | 100 | 11.4 | 14.9 | 7.66 | 0.00% | 100.0% | CPU avg/max: 1.23/1.30c | RAM avg/max: 5.08/5.08 GiB (42.3%) |
| elasticsearch_fp32 | 200 | 200 | 8.26 | 12.4 | 6.66 | 0.00% | 100.0% | CPU avg/max: 2.36/2.51c | RAM avg/max: 5.08/5.08 GiB (42.3%) |
| mongodb_fp32 | 20 | 20.1 | 35.4 | 38.1 | 26.9 | 0.00% | 100.0% | CPU avg/max: 0.44/0.46c | RAM avg/max: 5.12/5.12 GiB (42.7%) |
| mongodb_fp32 | 50 | 50 | 22.7 | 24.6 | 15.5 | 0.00% | 100.0% | CPU avg/max: 0.73/0.88c | RAM avg/max: 5.12/5.12 GiB (42.7%) |
| mongodb_fp32 | 100 | 100 | 16.2 | 19.9 | 13.2 | 0.00% | 100.0% | CPU avg/max: 0.77/0.80c | RAM avg/max: 5.12/5.12 GiB (42.7%) |
| mongodb_fp32 | 200 | 192 | 1.52e+03 | 1.58e+03 | 764 | 4.19% | 62.2% | CPU avg/max: 2.40/3.13c | RAM avg/max: 5.19/5.32 GiB (44.3%) |
| postgres_fp32 | 20 | 20.1 | 31.3 | 45.9 | 22.2 | 0.00% | 99.4% | CPU avg/max: 0.17/0.19c | RAM avg/max: 3.25/3.25 GiB (27.1%) |
| postgres_fp32 | 50 | 50 | 20.5 | 23.9 | 12.6 | 0.00% | 100.0% | CPU avg/max: 0.21/0.23c | RAM avg/max: 3.25/3.25 GiB (27.1%) |
| postgres_fp32 | 100 | 100 | 10.9 | 15 | 8.05 | 0.00% | 100.0% | CPU avg/max: 0.32/0.37c | RAM avg/max: 3.25/3.25 GiB (27.1%) |
| postgres_fp32 | 200 | 200 | 6.92 | 12.9 | 4.96 | 0.00% | 100.0% | CPU avg/max: 0.35/0.40c | RAM avg/max: 3.25/3.25 GiB (27.1%) |

## 8. Charts

![ANN Pareto](charts/ann_pareto.png)
![Filtered Selectivity](charts/filtered_selectivity.png)
![Concurrent Requests Response](charts/concurrency_response.png)
![Resource Peaks](charts/resource_peaks.png)
