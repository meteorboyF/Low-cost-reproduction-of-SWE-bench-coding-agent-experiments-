# Resources, throughput and reliability (P1, P1q, V2 E2B)

## P1 — Colab L4 24 GB, bf16 E4B, vLLM 0.22.1, 131k ctx

- Rollouts: 1620 (180 tasks)
- Rollout wall time (s): median 285, p90 698, max 8017; total 179 rollout-hours (concurrent)
- Tokens per rollout: prompt median 62k (p90 177k), completion median 4.7k (p90 11.1k); total 142M prompt + 10.6M completion
- Grading (Docker, official spec) per non-empty patch (s): n=980, median 22, p90 54
- Task wall time (all cell-runs of a task, rollout + grading, s): median 644, p90 2381
- Image pulls: n=186, median 30 s, p90 214 s; lowest free disk seen 152 GB
- Driver wall time: 36.4 h elapsed, ~8.5 h waiting for a down server, ~27.9 h active
- Reliability: endpoint-down log lines 200, pull failures/retries 1, rollouts retried as infrastructure 10 {'APIError': 10}

## P1Q — MangoLab H200 MIG slice (~15 GiB cap), 4-bit QAT E4B, vLLM 0.22.1, 64k ctx

- Rollouts: 1080 (180 tasks)
- Rollout wall time (s): median 90, p90 184, max 1981; total 34 rollout-hours (concurrent)
- Tokens per rollout: prompt median 61k (p90 163k), completion median 4.9k (p90 10.9k); total 88M prompt + 6.7M completion
- Grading (Docker, official spec) per non-empty patch (s): n=595, median 16, p90 41
- Task wall time (all cell-runs of a task, rollout + grading, s): median 208, p90 488
- Image pulls: n=181, median 38 s, p90 345 s; lowest free disk seen 141 GB
- Driver wall time: 16.8 h elapsed, ~0.0 h waiting for a down server, ~16.8 h active
- Reliability: endpoint-down log lines 0, pull failures/retries 38, rollouts retried as infrastructure 234 {'InternalServerError': 6, 'error': 228}

## V2E2B — MangoLab H200 MIG slice (~15 GiB cap), bf16 E2B, vLLM 0.22.1, 131k ctx

- Rollouts: 540 (180 tasks)
- Rollout wall time (s): median 74, p90 311, max 1003; total 19 rollout-hours (concurrent)
- Tokens per rollout: prompt median 69k (p90 333k), completion median 7.1k (p90 29.2k); total 80M prompt + 6.7M completion
- Grading (Docker, official spec) per non-empty patch (s): n=257, median 10, p90 44
- Task wall time (all cell-runs of a task, rollout + grading, s): median 176, p90 504
- Image pulls: n=180, median 44 s, p90 365 s; lowest free disk seen 92 GB
- Driver wall time: 9.2 h elapsed, ~0.4 h waiting for a down server, ~8.8 h active
- Reliability: endpoint-down log lines 5, pull failures/retries 3, rollouts retried as infrastructure 0 {}

## Interruptions handled (from PREREG amendments / logs)

- Colab session ended (24 h limit) mid-P1 → driver paused, resumed on a new session/URL.
- Laptop reboot (unknown cause) → both drivers stopped; resumed from per-task records.
- DNS outage (~1 h) → 38 P1q tasks failed to pull; re-run after the pull-retry fix.
- Cloudflare 100 s first-byte limit (HTTP 524) → streaming transport.
- Intermittent vLLM `InternalServerError` on one task (MangoLab) → retried as infrastructure.
