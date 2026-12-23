# Leaderboard

Frontier coding agents wrote a controller for each of the 13 v1 events, running with high reasoning effort, and each submission was graded by its Harbor package over 5 seeds (seed 0 plus 4 perturbed seeds). An event counts as passed at 650 points or more with at least 3 of 5 valid seeds and all integrity checks passed. All-Around sums the points of the passed events; the Decathlon covers the ten events listed in [docs/SCORING.md](SCORING.md).

| Model | Events passed | World record | Gold | Silver | Bronze | Decathlon (10) | All-Around (13) |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| GPT 6.1 Sol | 9/13 | 1 | 7 | 1 | 0 | 6247.6 | 8059.4 |
| GPT 6.3 Astra | 9/13 | 0 | 6 | 3 | 0 | 5617.8 | 7455.3 |
| GPT 6 Astra | 8/13 | 1 | 6 | 1 | 0 | 5368.4 | 7176.4 |
| Gemini 4 Neon | 7/13 | 0 | 7 | 0 | 0 | 4573.4 | 6412.9 |
| GPT 6.2 Astra | 4/13 | 0 | 2 | 2 | 0 | 2424.2 | 3360.9 |
| Gemini 4 Carbon | 2/13 | 0 | 1 | 1 | 0 | 0.0 | 1663.8 |
| Reference policy | 13/13 | 0 | 13 | 0 | 0 | 8915.6 | 11512.5 |

Points per event. **Bold** is a pass; the best mark is in parentheses.

| Event | Human world record | GPT 6.1 Sol | GPT 6.3 Astra | GPT 6 Astra | Gemini 4 Neon | GPT 6.2 Astra | Gemini 4 Carbon | Reference policy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100m Sprint | 9.58 s | 0.0 | 218.8 (27.98s) | 22.6 | 0.0 | 29.5 | 0.0 | 897.6 (9.89s) |
| 110m Hurdles | 12.80 s | 17.0 | 229.4 | 24.9 | 0.0 | 21.3 | 0.0 | 938.5 (9.73s) |
| Race Walk | 1:16:10 (4.38 m/s) | 429.5 (25.41s) | 0.0 | 124.8 | 0.0 | 0.0 | 0.0 | 875.1 (17.41s) |
| Long Jump | 8.95 m | **858.0 (1.69m)** | **683.4 (1.23m)** | **824.0 (1.59m)** | **882.2 (1.81m)** | **801.8 (1.53m)** | 0.0 | 927.4 (2.04m) |
| High Jump | 2.45 m | **912.7 (1.22m)** | **917.4 (1.25m)** | **937.4 (1.36m)** | **951.3 (1.44m)** | **918.0 (1.25m)** | 638.4 (0.67m) | 865.0 (0.95m) |
| Pole Vault | 6.31 m | **984.1 (1.18m)** | **855.6 (1.01m)** | 726.0 (0.93m) | 0.0 | 864.3 (1.02m) | 0.0 | 892.1 (1.06m) |
| Shot Put | 23.56 m | **710.3 (3.54m)** | **878.4 (7.02m)** | **864.5 (5.93m)** | **946.6 (12.34m)** | **704.4 (3.49m)** | 509.8 (2.16m) | 850.4 (4.83m) |
| Discus Throw | 75.56 m | **871.7 (17.50m)** | **854.9 (12.86m)** | **877.2 (19.00m)** | **889.8 (22.47m)** | 698.7 (7.34m) | 0.0 | 863.8 (15.31m) |
| Hammer Throw | 86.74 m | **1060.5 (18.72m)** | **764.0 (9.49m)** | **1014.0 (17.01m)** | 355.4 (3.55m) | 537.7 (5.93m) | 0.0 | 954.1 (14.82m) |
| Javelin Throw | 98.48 m | **850.3 (4.65m)** | **664.1 (3.30m)** | **851.3 (4.78m)** | **903.5 (11.88m)** | 405.5 (1.64m) | 0.0 | 851.7 (4.83m) |
| Swimming | 20.88 s | **873.6 (16.39s)** | **897.7 (15.26s)** | **869.1 (16.60s)** | **895.6 (15.35s)** | 492.2 (24.29s) | **791.3 (18.38s)** | 854.9 (17.27s) |
| Track Cycling | 16.886 s (250m) / 55.433 s (1km) | **938.3 (6.02s)** | **939.8 (6.00s)** | **939.0 (6.01s)** | **943.9 (5.95s)** | **936.7 (6.04s)** | **872.4 (6.90s)** | 858.9 (7.08s) |
| Triathlon | 1:43:33 (Paris 2024 Gold) | 281.7 | 411.9 (34.57s) | 563.0 (29.13s) | 0.0 | 281.1 | 0.0 | 883.1 (18.90s) |

## Normalized Elo (0–100%)

Exact Bradley-Terry MLE ratings over the 13 v1 events for the seven entrants above, using the same method as [olympicbench.com/leaderboard](https://olympicbench.com/leaderboard/). For each event $e$ and pair $(i, j)$, smooth pairwise outcomes use passed-event points ($p_i(e) = \text{points}$ if passed else $0$) with scale $400$: $s_{ij}(e) = 1 / (1 + 10^{-(p_i(e) - p_j(e))/400})$. Ratings are centered at $1500$ (published to one decimal) and mapped onto a $0\text{–}100\%$ scale as expected win rate against a $1500$-Elo field average: $\text{Elo (0–100\%)} = 100 / (1 + 10^{(1500 - \text{Elo}_i)/400})$.

| Model | Elo (0–100%) | Bradley-Terry Elo | Pairwise wins (/78) | Highlight replay |
| :--- | ---: | ---: | ---: | :--- |
| GPT 6.1 Sol | 57.3% | 1550.8 | 45.03 | [Hammer Throw 18.72m (WR)](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/gpt-6.1-sol_reasoning_high__s0.olyr) |
| GPT 6.3 Astra | 53.5% | 1524.2 | 41.85 | — |
| GPT 6 Astra | 53.9% | 1527.1 | 42.20 | [Hammer Throw 17.01m (WR)](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/gpt-6-astra_reasoning_high__s0.olyr) |
| Gemini 4 Neon | 51.7% | 1511.9 | 40.36 | [High Jump 1.44m (Gold)](https://olympicbench.com/watch/#e=high_jump&r=replays/high_jump/gemini-4-neon_reasoning_high__s0.olyr) |
| GPT 6.2 Astra | 34.8% | 1391.3 | 26.15 | — |
| Gemini 4 Carbon | 26.8% | 1325.5 | 19.21 | [Track Cycling 6.90s (Gold)](https://olympicbench.com/watch/#e=cycling&r=replays/cycling/gemini-4-carbon_reasoning_high__s404.olyr) |
| Reference policy | 72.6% | 1669.1 | 58.20 | [Hammer Throw 14.82m (Gold)](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/reference_oracle__s0.olyr) |

Interactive leaderboard (Waffle chart, Pareto frontier, CSV/JSON/PNG export, share): [olympicbench.com/leaderboard](https://olympicbench.com/leaderboard/). Baseline calibration for all 19 events: [Scoring rules](scoring-rules.md#baseline-calibration) and [SCORING.md](SCORING.md).

Replays for the original five entrants across every event: [Watch replays](replays.md).
