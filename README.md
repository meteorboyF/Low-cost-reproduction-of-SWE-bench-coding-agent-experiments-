# Low-cost reproduction of SWE-bench coding-agent experiments

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24908284.svg)](https://doi.org/10.5281/zenodo.24908284)

Code, notebooks, pre-registration log and run records for the article

> G. B. Fardeen, H. H. Sonet, F. A. Himu, K. B. Jahangir, M. M. Islam. *Low-cost reproduction of SWE-bench
> coding-agent experiments by decoupled model serving and task-major execution.* Submitted to MethodsX.

The method reproduces the SWE-bench Verified agent experiments of Dente et al. (2026,
[doi:10.1145/3843282.3844442](https://doi.org/10.1145/3843282.3844442)) on a free or low-cost GPU and a single laptop.
The GPU only serves the model (vLLM) behind an authenticated tunnel with streamed replies. The laptop runs the agent
containers and the official SWE-bench grader; each task image is pulled once, shared by all conditions and deleted after
grading, so at most four images are on disk at once and the 180 tasks need 20–30 GB of disk instead of about 430 GB. An environment check, retry rules for infrastructure failures and a pre-registered
analysis keep interruptions out of the scored data.

## Validation

All comparisons were registered in `docs/PREREG.md` before the corresponding runs.

| Check | Result |
|---|---|
| Reference (gold) patches resolved under the replication's executor and grader | 180 / 180 |
| Gemma 4 E4B, free-form agent, bf16, Colab L4, 3 runs | 15.9% against 14.6% published (+1.3 pp; margin ±5 pp) |
| Gemma 4 E2B, free-form agent, bf16, shared H200 slice, 3 runs | 4.6% against 5.0% published (−0.4 pp; margin ±3 pp) |
| 4-bit QAT E4B against bf16 (equivalence margin ±5 pp) | equivalent with reasoning disabled, not with reasoning enabled |
| Infrastructure failures in the final data (3,240 rollouts) | 0 |

## Repository layout

| Path | Contents |
|---|---|
| `driver/` | `run_taskmajor.py`, the task-major driver; `run_gold_taskmajor.py`, the gold-patch check |
| `patches/` | patch series for the original code at commit `e77f8a0` (net change: 212 lines added, 5 removed, in 4 files): Docker backend, environment check, optional streaming transport, optional first-action parsing |
| `notebooks/` | model-server notebooks for Colab L4 (`serve_gemma4.ipynb`, bf16 E4B) and a shared GPU (`serve_mangolab.ipynb`, 4-bit E4B; `serve_mangolab_e2b.ipynb`, bf16 E2B), the Colab Apptainer test, and in `build/` the scripts that generate them |
| `tools/` | scripted OpenAI-compatible server for GPU-free plumbing tests; memory guard for two drivers on one laptop |
| `analysis/` | registered analyses and their outputs (`P1_RESULTS.md`, `RESOURCES.md`, `MECHANISMS.md`) and the script that draws Figure 2 |
| `runs/` | run records: `p1` (bf16 E4B, 1,620 rollouts), `p1q` (4-bit E4B, 1,080), `v2e2b` (bf16 E2B, 540), `gold_all` (gold-patch check), and the driver logs |
| `docs/PREREG.md` | pre-registration log: questions, margins, decision rules and amendments, each written before the run it governs |

`docs/PREREG.md` was written in the original working tree, where these folders lived under `paper/`; a path such as
`paper/runs/p1` there corresponds to `runs/p1` here.

## Requirements

- Laptop or workstation: Linux, Docker, Python ≥ 3.12 with [uv](https://docs.astral.sh/uv/), at least 60 GB of free
  disk (images in use take 20–30 GB; the driver stops pulling below 30 GB free) and about 14 GB of RAM. No GPU.
- GPU: a Google Colab L4 session for bf16 E4B, or any GPU with about 24 GB that runs vLLM 0.22.1; about 15 GiB suffices
  for bf16 E2B or 4-bit E4B.

## Quick start

1. Original code and patch:
   ```bash
   git clone https://github.com/dario-tnn/who-should-own-the-loop external/who-should-own-the-loop
   cd external/who-should-own-the-loop
   git checkout e77f8a0
   git am ../../patches/0001-docker-backend-and-env-probe.patch
   uv sync --frozen
   cd ../..
   ```
2. Gold-patch check (no GPU; pulls and removes one task image at a time):
   ```bash
   SWEPIPE_BACKEND=docker external/who-should-own-the-loop/.venv/bin/python driver/run_gold_taskmajor.py
   ```
3. Optional plumbing test without a GPU: start `python3 tools/fake_openai.py --port 8999` and run step 5 with
   `--base-url http://127.0.0.1:8999/v1 --only <instance id>`.
4. Model server: open `notebooks/serve_gemma4.ipynb` in Colab with an L4 runtime and run all cells
   ([open in Colab](https://colab.research.google.com/github/meteorboyF/Low-cost-reproduction-of-SWE-bench-coding-agent-experiments-/blob/main/notebooks/serve_gemma4.ipynb)).
   The notebook prints the endpoint and a fresh random key; store them on the laptop, never in the repository:
   ```bash
   mkdir -p ~/.config/g4a-paper && chmod 700 ~/.config/g4a-paper
   printf 'G4A_BASE_URL=%s\nLLM_API_KEY=%s\n' 'https://<printed>.trycloudflare.com/v1' '<printed key>' > ~/.config/g4a-paper/endpoint.env
   chmod 600 ~/.config/g4a-paper/endpoint.env
   ```
5. Run a registered experiment (here the E4B calibration, three runs). The driver is resumable: after any
   interruption, run the same command again, with the new endpoint if the GPU session changed.
   ```bash
   cd external/who-should-own-the-loop
   set -a && . ~/.config/g4a-paper/endpoint.env && set +a
   SWEPIPE_BACKEND=docker SWEPIPE_STREAM=1 .venv/bin/python ../../driver/run_taskmajor.py \
       --model openai/gemma4-e4b --base-url "$G4A_BASE_URL" --tag mine \
       --cells "a:think:def" --runs 3 --tasks-parallel 2 --prefetch 2 --results-dir ../../runs/mine
   ```
   Conditions are given as `name:think|nothink:def|<temperature>`; all conditions run concurrently on each task image.
6. Analysis (no GPU):
   ```bash
   uv venv .venv-stats && uv pip install --python .venv-stats -r requirements-analysis.txt
   .venv-stats/bin/python analysis/p1_analysis.py       # -> analysis/P1_RESULTS.md
   .venv-stats/bin/python analysis/resources.py         # -> analysis/RESOURCES.md
   .venv-stats/bin/python analysis/mechanisms.py        # -> analysis/MECHANISMS.md (needs step 1)
   .venv-stats/bin/python analysis/fig_calibration.py   # -> fig2_calibration.pdf (needs step 1)
   ```

## Run records

Each run directory follows the original study's layout: `tasks/<instance>.json` holds the trajectory, patch, exit
status and grade; `logs/run_evaluation/` holds the official grader's report; `metrics.json` holds the run totals. The
original study's table scripts therefore read these records unchanged. Tunnel hostnames in the records and logs are
replaced by `REDACTED-TUNNEL`; API keys were never written to any record.

## License and attribution

The code, notebooks and documentation in this repository are released under the MIT License (see `LICENSE`). The
patch modifies the original study's code, which is © its authors and MIT-licensed
([who-should-own-the-loop](https://github.com/dario-tnn/who-should-own-the-loop)). SWE-bench task images and data are
used under their own licenses and are not redistributed here. Gemma 4 models are subject to Google's Gemma terms.

## Citation

Version 1.0.0 of this repository is archived on Zenodo: https://doi.org/10.5281/zenodo.24908284. See `CITATION.cff`.
Please also cite Dente et al. (2026) for the original study.
