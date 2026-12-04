# P1 / P1q results (pre-registered analysis)

Data: P1 1620 rollouts (180 tasks x 9 cell-runs); P1q 1080 rollouts (180 tasks x 6 cell-runs). Infra exits left: P1 0, P1q 0. Bootstrap: 10000 task-clustered resamples, seed 2026.

## P1 — bf16 E4B, free-form (mini-swe-agent), 180 tasks

| cell | thinking | T | runs (resolved / 180) | mean resolved % |
|---|---|---|---|---|
| a | on | 1.0 | 25 / 34 / 27 | **15.9** |
| b | off | 1.0 | 20 / 16 / 23 | **10.9** |
| c | off | 0.2 | 22 / 27 / 15 | **11.9** |

**Calibration rule:** P1a = 15.9% vs Dente et al. 14.6% → difference +1.3 pp → EQUIVALENT (within ±5 pp).

| contrast | paired Δ (pp) | 95% CI (bootstrap) | GLMM log-odds (sd) | p | Holm p | registered band | verdict |
|---|---|---|---|---|---|---|---|
| H1: b − a (thinking off) | -5.0 | [-8.5, -1.5] | -0.74 (0.18) | 0.000 | 0.000 | +3 to +15 | **FALSIFIED** |
| H2: c − b (T 0.2 vs 1.0) | +0.9 | [-2.0, +3.9] | +0.11 (0.17) | 0.514 | 0.514 | −3 to +6 | **IN BAND** |
| (c − a, for the decision rule) | -4.1 | [-7.6, -0.6] | -0.59 (0.17) | 0.001 | – | – | – |

**Decision rule:** max(P1b, P1c) − P1a = -4.1 pp < +5 pp → **Dente et al.'s gap holds against this objection; the paper leads with RQ3–RQ6**.

### Secondary outcomes (P1, per rollout)

| cell   |   resolved % |   empty patch % |   early submit (Submitted, empty) % |   RepeatedFormatError % |   malformed actions / rollout |   turns / rollout |   prompt tok / rollout (k) |   completion tok / rollout (k) |   wall s / rollout |
|:-------|-------------:|----------------:|------------------------------------:|------------------------:|------------------------------:|------------------:|---------------------------:|-------------------------------:|-------------------:|
| a      |         15.9 |            28.9 |                                25.7 |                     4.6 |                           2   |              13.2 |                       94.4 |                            6.8 |              412.7 |
| b      |         10.9 |            43.9 |                                17.8 |                    28   |                           1.8 |              10.9 |                       82.8 |                            5.8 |              350.7 |
| c      |         11.9 |            45.7 |                                21.1 |                    26.3 |                           1.6 |              11.5 |                       85.8 |                            7   |              430.9 |

## P1q — 4-bit QAT E4B (MangoLab, 64k context) vs bf16 (P1)

| cell | P1q runs (resolved / 180) | P1q mean % | P1 mean % | paired Δ q4 − bf16 (pp) | 90% CI | TOST ±5 pp | sensitivity (excl. context-window tasks) |
|---|---|---|---|---|---|---|---|
| a | 16 / 25 | 11.4 | 15.9 | -4.5 | [-8.0, -1.2] | not shown | -4.6 [-8.0, -1.2] (n=178) |
| b | 21 / 25 | 12.8 | 10.9 | +1.9 | [-0.7, +4.5] | EQUIVALENT | +1.9 [-0.7, +4.7] (n=178) |
| c | 21 / 19 | 11.1 | 11.9 | -0.7 | [-3.3, +1.9] | EQUIVALENT | -1.0 [-3.7, +1.6] (n=178) |

Context-window exits (64k cap) in P1q: 2 rollouts on 2 task(s): ['pallets__flask-5014', 'sphinx-doc__sphinx-8269'].

**Decision rule:** not all three cells shown equivalent → **main comparisons stay on Colab bf16**; 4-bit results are reported for RQ1 only.

### Secondary outcomes (P1q, per rollout)

| cell   |   resolved % |   empty patch % |   early submit (Submitted, empty) % |   RepeatedFormatError % |   malformed actions / rollout |   turns / rollout |   prompt tok / rollout (k) |   completion tok / rollout (k) |   wall s / rollout |
|:-------|-------------:|----------------:|------------------------------------:|------------------------:|------------------------------:|------------------:|---------------------------:|-------------------------------:|-------------------:|
| a      |         11.4 |            38.6 |                                34.4 |                     5   |                           2.6 |              13.2 |                       93.6 |                            6.4 |              121.6 |
| b      |         12.8 |            48.3 |                                21.4 |                    28.9 |                           1.9 |              10.7 |                       76.8 |                            5.4 |              101.8 |
| c      |         11.1 |            47.8 |                                20.6 |                    28.9 |                           1.8 |              10.9 |                       72.9 |                            6.9 |              115.9 |
