# Pre-registration log (paper)

Each entry is written and committed **before** its runs start. Outcomes are appended below each entry, never edited
above it. Code under test: Dente et al. `swepipe` @ e77f8a0 (MIT, `paper/external/who-should-own-the-loop`), plus our
patches listed per entry.

## P0 — infrastructure check (registered 2026-11-30, before running)
- Laptop (Ubuntu 26.04, Docker 29 + Apptainer 1.4.5 from apt) runs the rollout and grading containers, exactly as
  their code does on their cluster (Apptainer, writable sandbox). The model is served on a Colab L4 (vLLM 0.22.1,
  `google/gemma-4-E4B-it` bf16 — their precision) and reached through an API-key-protected Cloudflare tunnel.
- Steps:
  1. `scripts/verify_groundtruth.py --dataset swebench-verified-easy --sample-size 5`: gold patches resolve 5/5.
  2. `main.py --arm miniswe --sample-size 5` with their flags: completes, writes metrics, 0 infra errors.
- Pass: 5/5 gold resolved, and the rollout run completes with no tunnel/container errors. Otherwise fix before P1.
- **Outcome step 1 (2026-12-01 00:45 +06): PASS.** Gold patches 5/5 resolved under their evaluator (Apptainer 1.4.5,
  `SWEPIPE_SIF_DIR=~/swebench-sif/swebench`): django-13741, -14752, -16595, scikit-learn-25232, sympy-19954. Staging
  took ~33 min for 5 images (~6.6 min/image, 2 in parallel). Disk: SIF 1.05–1.80 GB per task (mean ~1.2 GB) plus an
  11 GB layer cache. Extrapolated to 180 tasks: ~215 GB of SIFs vs 199 GB free → **all 180 do not fit at once**.
  The 180 tasks by repo: django 91, sympy 25, sphinx 19, scikit-learn 13, matplotlib 10, pytest 8, xarray 5,
  astropy 4, pylint 3, flask 1, requests 1.

- **Outcome step 2, plumbing with a scripted stand-in model (2026-12-01, no GPU):** patch
  `paper/patches/0001-docker-backend-and-env-probe.patch` (their code + `SWEPIPE_BACKEND=docker` for grading and rollouts,
  a pre-agent check that `python` is the image's testbed env, loud errors for not-yet-ported pipeline arms).
  - Docker: gold 5/5; rollouts 15/15 tasks over 3 runs submit a patch with `python` = testbed env.
  - Apptainer: gold 5/5, but on 3 of 7 identical runs **every** task ran with the base conda python (conda
    activation silently fails inside the sandbox). Not reproducible by hand; not seen in the authors' runs (0 tasks
    with base-env-only traces in 33 free-form runs). Root cause unknown. Also needed `TMPDIR` on disk (`/tmp` is
    a 7.5 GB tmpfs).
  - Disk (Docker): published SWE-bench images share only a 2.2 GB base; 1.8–4.7 GB unique per task → ~430 GB for
    the 180 tasks (vs ~215 GB as Apptainer files; 182 GB free).
  - **Decision pending (user):** Docker on a ≥1 TB external SSD (recommended), or Docker in ~4 batches per phase.
    Apptainer is not used for P1 unless its failure is explained. A run where the env check fails on > 5% of tasks
    is re-run, not analysed (same rule as tunnel/container errors).

## P1 — is the free-form Gemma baseline handicapped by thinking and temperature? (registered 2026-11-30, before running)
**Question.** Dente et al.'s free-form E4B baseline (14.6%; runs 12.8 / 13.3 / 17.8) ran only with thinking ON and
temperature 1.0, and stopped after ~11 of 50 turns. Does thinking off and/or a lower temperature raise it?

**Design.** Their code and settings except the factor varied: `--dataset swebench-verified-easy` (180 tasks),
`--arm miniswe --max-steps 50 --max-tokens 20000`, sampling preset `gemma` (top_p 0.95, top_k 64), concurrency 10
(5 if the L4 saturates; recorded). Model `google/gemma-4-E4B-it` bf16, vLLM 0.22.1, `--max-model-len 131072`
(any fallback recorded as a deviation).

| cell | thinking | temperature | runs |
|---|---|---|---|
| P1a (calibration = their setting on our hardware) | on | 1.0 | 3 |
| P1b | off | 1.0 | 3 |
| P1c | off | 0.2 | 3 |

Run order is interleaved (a, b, c, a, b, c, …) so time-of-day or tunnel effects do not line up with one cell.

**AMENDMENT 1 (2026-12-01, before any P1 run): execution.**
- Backend: Docker (`SWEPIPE_BACKEND=docker`, patch in `paper/patches/`), not Apptainer: Apptainer silently ran 3 of 7
  plumbing runs with the wrong Python (P0 step 2). Every rollout checks `python` = testbed env before the agent
  starts; a failure is an infra error (> 5% of tasks in a cell-run → re-run).
- Order: **task-major** (`paper/run_taskmajor.py`). For each task: pull its image once, run all 9 cell-runs on it
  concurrently, grade them, remove the image. This replaces the interleaved run order above. It pairs the cells
  more tightly (same task, same time, same server state) and keeps ≤ ~4 images on disk (the 180 images need ~430 GB).
- Concurrency: 2 tasks × 9 cell-runs ≈ 18 concurrent requests (theirs: 10). Their agent has no wall-clock limit (50
  steps, per-command timeout only), so concurrency changes speed, not outcomes.
- Plumbing verified with a scripted model: 6 tasks × up to 9 cell-runs, rollouts + grading + metrics in their format.

**AMENDMENT 2 (2026-12-01, before any P1 run): transport, infra guards, smoke test.**
- Real-model smoke (2 tasks × 3 cells × 1 run, `paper/runs/p0real`): end to end OK, 6/6 graded, 2 resolved. It also
  showed a Cloudflare HTTP 524: the quick tunnel drops a request whose first byte takes > ~100 s, and the client
  silently re-asked — which would bias long (thinking-on) generations toward shorter ones. Fix: `SWEPIPE_STREAM=1`
  streams each reply and reassembles it (litellm `stream_chunk_builder`). Checked against the live server at T 0,
  thinking on and off: identical content, finish reason, completion tokens and reasoning text (the non-streamed
  message only adds `provider_specific_fields = {reasoning: None, refusal: None}`).
- Driver guards: the endpoint is health-checked before each task; any rollout ending in an `error:` exit status
  (the authors' 540 E4B rollouts had none) is treated as infrastructure, discarded and retried (≤ 3), never scored.
- Server: Colab L4, vLLM 0.22.1, transformers 5.10.2 (Colab's preinstalled version lacked gemma4; 5.10.0 was
  yanked), `--max-model-len 131072` (no deviation), bf16 `google/gemma-4-E4B-it`.

**Outcomes.**
- Primary: resolved rate (official swebench grading, as in their code).
- Secondary: empty patches, malformed actions, average turns, early submissions (submitted with an empty patch),
  tokens per task, wall time.

**Calibration rule.** If P1a's mean is within ±5 pp of 14.6, our setup counts as equivalent to theirs. Otherwise,
report the shift and compare P1b/P1c against **our** P1a (paired), not against their number.

**Hypotheses and bands.**
- H1: P1b − P1a = +3 to +15 pp (pilot: thinking off ≈ 2× E4B solves in our competition harness). Falsified if the
  paired difference ≤ +2 pp and the upper 95% CI < +5 pp.
- H2: P1c − P1b = −3 to +6 pp.

**Analysis.** Per-task paired comparison over 3 runs per cell: task-clustered bootstrap 95% CI (10,000 resamples)
and a mixed-effects logistic regression (task random effect). Holm correction over the two contrasts.

**Decision rule.**
- If max(P1b, P1c) − P1a ≥ +10 pp: baseline sensitivity becomes the headline. Next: the same cells for E2B, **and
  the pipeline arm with thinking off** (P2) — the fair gap compares each arm at its own best setting.
- If < +5 pp: Dente et al.'s gap holds against this objection. The paper then leads with RQ3–RQ6.

**Abandon / re-run.** A run with > 5% of tasks lost to tunnel or container errors is re-run, not analysed.

**Compute.** 9 runs × ~1–1.5 h on a Colab L4 ≈ 10–14 L4-hours (≈ 50–70 of ~500 Colab units; check the rate shown
in Colab).

## P1q — does the 4-bit model behave like the full-precision one? (registered 2026-12-01, before running)
**Question.** For each P1 setting, does the 4-bit QAT Gemma 4 E4B (the competition checkpoint
`google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2`) resolve the same tasks as bf16 E4B? Two uses: RQ1 (the result
on realistic small-GPU deployments) and a practical decision — whether later phases can run on the free MangoLab GPU.

**Design.** Same code, patch, 180 tasks, cells a/b/c and sampling as P1; **2 runs per cell** (6 cell-runs per task).
Server: MangoLab H200 MIG slice, vLLM 0.22.1 + transformers 5.10.2 from a uv CPython 3.12 venv, fixed 3 GiB KV
cache, gloo instead of NCCL, no expandable segments (`paper/notebooks/serve_mangolab.ipynb`); the first
`--max-model-len` that starts out of 131072 / 65536 / 32768 (anything below 131072 recorded as a deviation).
A second task-major driver on the laptop (`--reverse`, `--tasks-parallel 1`, tag `p1q`) runs alongside P1; images in
use by the other driver are never removed.

**Analysis.** Per cell, the paired per-task difference q4 − bf16 (mean over each model's runs on that task);
task-clustered bootstrap 90% CI; equivalence (TOST) margin ±5 pp.

**Decision rule.** If all three cells' 90% CIs lie within ±5 pp, later phases may run on MangoLab 4-bit, each with
one bf16 calibration cell on Colab. Otherwise the main comparisons stay on Colab bf16 and the 4-bit results are
reported only for RQ1.

**Abandon / re-run.** Same infra rule as P1 (> 5% of a cell-run's tasks lost → re-run). If the shared MangoLab
GPU is repeatedly unavailable, stop and report what was completed.
- **Amendment P1q-1 (2026-12-01, before running):** settings from the competition's working MangoLab config: also no
  pinned host memory (vLLM did not start without it there), fixed KV cache **2 GiB**, `--max-model-len` **65536**
  (fallback 32768), GPU budget ~13 GiB. 64k covers every P1 rollout so far (552 rollouts: p99 ~28k tokens, max ~57k,
  estimated from transcripts), so the shorter context is a recorded deviation that should not bind. The 4-bit model
  is the competition download already on MangoLab.

## AMENDMENT 3 to P1 and P1q (2026-12-03, before resuming; no outcome analysis has been done)
- **Interruptions.** Colab's session ended 2026-12-02 10:42 (24 h limit); P1 waited at 150/180. The laptop then
  rebooted (~23:00, cause unknown), stopping both drivers. P1q had run all 180 tasks by 18:47.
- **P1q DNS outage.** Between ~18:00 and 19:00 the laptop could not resolve Docker Hub; 38 tasks (34 django, 4 astropy)
  failed to pull. The driver's final pass then rolled those tasks out anyway and recorded the pull failures, so the
  run looked complete. **The P1q final metrics of 2026-12-02 18:47 are invalid** (renamed `metrics.stale-*.json`).
- **Driver fixes (before resuming):** image pulls retry for ~30 min (15 tries, 2 min apart); exits that are server or
  transport exceptions (`InternalServerError`, `APIConnectionError`, …) count as infrastructure like `error:` exits
  (one task, django-13406, had `InternalServerError` in all 6 P1q cell-runs); the final pass refuses to write metrics
  while any (task, cell-run) pair is unfinished.
- **Rule for pairs still failing after all retries:** if they are ≤ 2% of tasks, finalise with `--finalize`; those
  tasks are listed (`<tag>_unfinished.json`) and excluded pairwise from every comparison that involves them. If more,
  re-run later.
- **Context window (P1q only, 64k):** `ContextWindowExceededError` exits (2 rollouts so far) are the 4-bit
  deployment's real outcome and count as failures in the primary P1q analysis; a sensitivity analysis excludes tasks
  with any context-window exit.
- **P1q data complete (2026-12-03 06:32):** all 6 cell-runs × 180 tasks finished; 0 infrastructure exits left, no
  unfinished pairs (the 39 re-run tasks included django-13406, whose `InternalServerError` did not recur on retry).
  2 `ContextWindowExceededError` exits (b-r1, c-r1), handled as registered in Amendment 3. Analysis waits for P1.

## OUTCOME P1 + P1q (2026-12-03, analysis exactly as registered: `paper/analysis/p1_analysis.py` → `P1_RESULTS.md`)
- **Calibration: EQUIVALENT.** P1a (their setting on our hardware) 15.9% (runs 25/34/27 of 180) vs Dente et al. 14.6%
  → +1.3 pp. Our replication setup reproduces their free-form baseline.
- **H1 FALSIFIED — in the opposite direction.** Thinking off: b − a = **−5.0 pp** [95% CI −8.5, −1.5]; GLMM log-odds
  −0.74 (sd 0.18), Holm p < 0.001. Thinking off *hurts* bf16 E4B in this harness.
- **H2 IN BAND.** T 0.2 vs 1.0 (thinking off): c − b = +0.9 pp [−2.0, +3.9], p = 0.51.
- **Decision rule:** max(P1b, P1c) − P1a = −4.1 pp < +5 → Dente et al.'s free-form baseline was NOT handicapped by
  its thinking/temperature settings; the paper leads with RQ3–RQ6 (as pre-specified).
- **Mechanism (secondary):** with thinking off, 26–28% of rollouts end in `RepeatedFormatError` (the model emits two
  command blocks in one reply; mini-swe-agent accepts exactly one) vs 4.6% with thinking on; empty patches 44–46% vs
  29%. Note our competition pilot (thinking off ≈ 2×) used structured tool calls, which cannot produce two actions
  per reply → the effect of thinking appears to depend on the action interface (hypothesis for P2, not a finding).
- **P1q decision: main comparisons stay on Colab bf16.** 4-bit vs bf16 (90% CI, TOST ±5 pp): thinking on −4.5 pp
  [−8.0, −1.2] (not equivalent); thinking off +1.9 [−0.7, +4.5] and −0.7 [−3.3, +1.9] (equivalent). Sensitivity
  excluding the 2 context-window tasks: unchanged. 4-bit results are reported for RQ1 only.

## V1 — full ground-truth gate on the replication setup (registered 2026-12-03, before running)
- What: every one of the 180 tasks' gold patches graded with the same Docker executor, official swebench spec and
  grader the experiments used (`paper/run_gold_taskmajor.py`, one image on disk at a time). Their own gate: 181/194
  on their cluster, the 14 failures excluded as ENV_INCOMPATIBLE (already outside the 180).
- Pass: 180/180 resolved. Any failure is re-run once (fresh container); a deterministic failure is reported with its
  failing tests and its effect on P1/P1q (that task cannot be resolved by any agent in our setup) — it is not
  silently dropped.

## P2 — does executing the first command recover thinking-off runs? (registered 2026-12-03, before running)
**Question.** In P1 (bf16), 27.6% of thinking-off rollouts (b) ended in `RepeatedFormatError` after replies with two
or more command blocks (thinking on: 4.4%), and thinking off lost −5.0 pp. Our competition pilot, where the agent
used structured tool calls (one call per reply by construction), found the opposite (thinking off ≈ 2×). Is the P1
penalty an interface effect? Intervention: `SWEPIPE_FIRST_ACTION=1` — when a reply has ≥ 2 command blocks, run the
first; zero blocks still raise mini's format error; nothing is added to the prompt.

**Design.** bf16 E4B on Colab L4 (P1q decision), same code/patch/tasks/sampling, task-major driver, infra rules of
Amendments 1–3. Cell-runs per task (all concurrent per task):

| cell | thinking | T | first-action | runs | role |
|---|---|---|---|---|---|
| d | off | 1.0 | yes | 3 | treatment (vs b) |
| e | on | 1.0 | yes | 3 | treatment (vs a) |
| a′ | on | 1.0 | no | 1 | drift control (vs P1a) |
| b′ | off | 1.0 | no | 1 | drift control (vs P1b) |

Primary controls are P1's a and b (3 runs each). Drift rule: if a′ or b′ differs from its P1 mean by more than ±5 pp,
report it and give the comparisons against the concurrent control as well.

**Hypotheses and bands (resolved rate, paired per task).**
- H3: d − b = +2 to +8 pp. (If the 27.6% format-error rollouts convert at roughly the 15% rate of the rest: ≈ +4.)
  Falsified if d − b ≤ 0 pp and the upper 95% CI < +2 pp.
- H4: d − a = −5 to +3 pp (thinking off with the fix is no longer clearly worse than thinking on).
- H5: e − a = −2 to +3 pp (with thinking on, format errors are rare, so the fix should change little).

**Analysis.** As P1: per-task means over runs, task-clustered bootstrap 95% CI (10,000, seed 2026), mixed-effects
logistic regression with a task random intercept; Holm over H3–H5. Secondary: format-error and multi-block reply
rates, empty patches, turns, share of rollouts that run python/tests, tokens, wall time.

**Decision rule.**
- H3 supported (d − b ≥ +2 pp, CI excludes 0): the thinking-off penalty is (partly) an interface effect — a finding
  for RQ6 and for "minimal harness ownership"; if additionally d ≥ a, P1's "thinking off hurts" is reported as
  specific to the one-block text interface.
- H3 falsified: thinking off hurts for reasons beyond the interface; P2 is reported as a negative control.

**Compute.** 8 cell-runs × 180 tasks on a Colab L4 ≈ 22–26 h (P1 needed ~24 h for 9) → expect one session restart.
- **P2 plumbing (2026-12-03, before running):** scripted model replying with two command blocks, Docker + streaming,
  1 task. Switch off: "Expected exactly 1 action, found 2" → `RepeatedFormatError`, no patch. Switch on: only the
  first command runs (observation shows its output), the run continues and submits (4 turns, 0 malformed). Unit test:
  2 blocks → first; 1 block → unchanged; 0 blocks → format error as stock.
- **P2 execution (2026-12-03, before running):** the switch is set per cell (driver cell spec `d:nothink:def:fa`,
  run counts per cell `:r1`), so all 8 cell-runs of a task run concurrently in one driver: `--tag p2 --cells
  "d:nothink:def:fa,e:think:def:fa,a2:think:def:r1,b2:nothink:def:r1" --runs 3` (a2 = a′, b2 = b′). Verified with the
  scripted two-block model: in one driver run, the no-switch cell hit `RepeatedFormatError` (3 malformed, no patch),
  the switch cell submitted (0 malformed).

## V2 — second calibration: Dente et al.'s E2B free-form baseline (registered 2026-12-03, before running)
- What: their exact E2B free-form setting (thinking on, T 1.0 via the gemma preset, 50 steps, 20k max tokens), bf16
  `google/gemma-4-E2B-it` (their precision), vLLM 0.22.1, 3 runs × 180 tasks, task-major driver (`--tag v2e2b`).
  Server: MangoLab H200 MIG slice (`paper/notebooks/serve_mangolab_e2b.ipynb`), `--max-model-len` 131072 if it fits,
  else 65536 (recorded deviation).
- Reference: their 5.0% (runs 3.9 / 5.6 / 5.6).
- Calibration rule: our mean within **±3 pp** of 5.0% → equivalent (±3 rather than P1's ±5 because the base rate is
  low; ±5 would accept a doubling). Secondary: the outcome profile (gave up / wrong patch / format errors / ran code)
  compared with theirs, as in MECHANISMS.md.
- Infra rules as Amendments 1–3. The laptop's memory guard pauses this driver (never P2) when memory is low.
- **V1 OUTCOME (2026-12-04 02:37): PASS, 180/180 gold patches resolved** under the Docker executor and the official
  swebench spec and grader (`paper/runs/gold_all/gold_summary.json`). No task needed a re-run.
- **V2 OUTCOME (2026-12-04 10:57): EQUIVALENT.** bf16 E2B on the MangoLab H200 slice (131k context, no deviation),
  their exact setting: resolved 7 / 11 / 7 of 180 → **4.6%** vs published 5.0% (7 / 10 / 10) → **−0.4 pp**, inside
  the registered ±3 pp band. 0 infrastructure exits, all pairs complete. Failure profile matches theirs: gave up
  44.6% vs 47.0%, wrong patch 41.5% vs 38.7%, ran python/tests 6.7% vs 6.9%, turns 11.9 vs 11.2 (MECHANISMS.md).
