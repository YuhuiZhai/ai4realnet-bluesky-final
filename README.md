# Risk-Energy-Based Joint Trajectory Optimization with Reinforcement Learning for Air Traffic Control

This repository packages the two controllers in the final AI4REALNET competition report: single-agent (SA) candidate-selection PPO and ten-aircraft multi-agent (MA) joint candidate-selection PPO. It contains frozen weights, the official native environment, the required deterministic planning components, compact report evidence, and ten representative one-second native trajectories.

The policies build obstacle-aware routes, search heading/speed candidates, qualify candidates with explicit risk and safety checks, and use a masked categorical PPO scorer to choose a candidate. The first ten seconds of the chosen plan are executed. No continuous policy refinement is used. Safety is measured by the official environment; the planner does not guarantee safe outcomes.

**Authors:** Yuhui Zhai and Wencheng Bao  
**Affiliation:** University of Illinois Urbana-Champaign (UIUC)  
**Contact:** [yuhui3@illinois.edu](mailto:yuhui3@illinois.edu), [wbao5@illinois.edu](mailto:wbao5@illinois.edu)

## Installation

Use Python **3.12.3**. Exact direct dependencies are in `requirements.txt`; the recorded environment is in `configs/installed_environment.json`. The official BlueSky-Gym source is vendored at commit **00930013219af4c17e509c3efc84a8becd0f3546**, branch `AI4REAL-NET-Competition`. Its reset, dynamics integration, reward and metric code are unchanged.

Run from the repository root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS instead: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_repository.py
```

Evaluation is CPU based, with one numerical-library thread per process. The verified host is Windows x86-64. Other platforms need the corresponding dependency wheels and have not been execution-tested. BlueSky uses the supplied `configs/bluesky.cfg` and a private output/cache directory, not a user's BlueSky configuration. A fresh simulator cache may take time to initialize.

`requirements-lock.txt` records all original installed dependency versions. Use it in place of `requirements.txt` when pinning the complete original environment. The consolidation test used a fresh environment installed from cached wheels because registry DNS was unavailable; its resolved versions are recorded separately in `provenance/isolated_environment.json`.

## Pretrained models

| Track | Selected policy | Optimized transitions | File |
|---|---|---:|---|
| SA | Categorical candidate-selection PPO | 4,096 | `models/sa_policy.pt` |
| MA | Categorical joint candidate-selection PPO | 5,120 | `models/ma_policy.pt` |

```text
SA  5443e398454cfec8aba1b732850ab188420420b92939b00a45051efb11e1b85a
MA  6b50244908b764ce53f113f0cf550d50686e9aa6dd5ac842e58d85d29a27a934
```

The model files are ordinary Git files, included in the commit; Git LFS and external model downloads are not required. Every evaluation verifies the hash and checkpoint transition count before execution. No other pretrained policy is included.

## Quick start

Each command completes one official scenario, preserving all aircraft outcomes and native one-second trajectories:

```bash
python scripts/evaluate.py --kind sa --episodes 1 --workers 1 --out outputs/smoke_sa
python scripts/evaluate.py --kind ma --episodes 1 --workers 1 --out outputs/smoke_ma
```

Repeat with `--resume` to skip completed scenarios. Use a separate output directory for each track/panel. BlueSky has process-global state, so SA and MA must run in separate processes.

## Evaluation protocols

Canonical evaluation uses one continuing seed-42 generator stream per track. Only global scenario zero receives native reset seed 42; subsequent resets continue the RNG. Parallel contiguous blocks restore the recorded pre-scenario RNG state. Every physical scene is checked against `configs/canonical_stream_manifest.json`. Scenario IDs are zero-based indices in that stream, not independently reseeded episodes.

```bash
python scripts/evaluate.py --kind sa --panel canonical --episodes 1000 --workers 4 --block-size 10 --out outputs/canonical_sa --resume
python scripts/evaluate.py --kind ma --panel canonical --episodes 1000 --workers 4 --block-size 10 --out outputs/canonical_ma --resume
```

The independent research panels use continuing official-generator streams **92812001 (SA)** and **87126001 (MA)**, rather than seed 42. Their generator states and fingerprints are written alongside each new run. They are independent of training; the SA panel informed R28's final system selection and is not an untouched post-selection holdout. Do not pool research and canonical results.

`--workers` controls simultaneous simulator processes; use one when sharing a machine with another evaluation. Candidate search retains its original 1.65 s search and 1.78 s fine-validation guards. Load and hardware can change candidate sets and outcomes, even with identical scenes and weights. The repository does not promise bitwise-identical full rollouts.

Completed aircraft records and latencies are saved after every scenario. Native 3,000 s timeouts and adverse initial states remain in the results. Operationally interrupted attempts remain in their block directories and are not counted as completed physical timeouts. Resume keeps complete scenarios and reruns missing ones in new directories; it never selects a favorable duplicate. Collection retains the first complete attempt in the supplied chronological root order, independent of outcome.

Collect a new evaluation using its own manifest:

```bash
python scripts/collect_evaluation.py --roots outputs/canonical_sa --manifest outputs/canonical_sa/stream_manifest.json --cache outputs/collection_cache --out outputs/collected_sa
python scripts/collect_evaluation.py --roots outputs/canonical_ma --manifest outputs/canonical_ma/stream_manifest.json --cache outputs/collection_cache_ma --out outputs/collected_ma
```

Collection reconciles native summaries, all nine official metrics and continuous one-second records. It includes per-aircraft/per-scenario tables, reference ratios, latency statistics, scene fingerprints, complete/missing episode lists, and duplicate/incomplete-attempt accounting. Pass multiple chronological `--roots` to reconcile preserved attempts from several output roots using the same stream manifest.

## Completed canonical evaluation

The final evaluation covers **1,000/1,000 scenarios in each track**, with contiguous indices **0–999** and no missing scenarios. Each track uses the official continuing seed-42 stream, with every physical scene fingerprint verified. All failures, native timeouts and unfavorable initial configurations are retained. The MA continuation reused 80 completed scenarios and evaluated the remaining 920 without repeating completed scenarios.

| Metric | SA | MA |
|---|---:|---:|
| Scenarios / controlled aircraft | 1,000 / 1,000 | 1,000 / 10,000 |
| Arrivals | 997 (99.70%) | 9,953 (99.53%) |
| Safe arrivals | 876 (87.60%) | 9,847 (98.47%) |
| Native timeouts | 3 | 47 |
| Separation events / aircraft | 0.1380 | 0.0082 |
| Separation exposure (s / aircraft) | 5.2240 | 0.3598 |
| Restricted-region events / aircraft | 0.0030 | 0.0066 |
| Restricted-region exposure (s / aircraft) | 0.1700 | 0.3253 |
| Sector exit events / aircraft | 0.0000 | 0.0013 |
| Outside-sector exposure (s / aircraft) | 0.0000 | 0.0645 |
| Flight time (s / aircraft) | 1,045.3590 | 958.8983 |
| Native total reward / aircraft | -4.8940 | -0.1115 |

Safe arrival requires goal capture without separation, restricted-region or sector exposure. All ten aircraft arrive safely in **922/1,000 MA scenarios**. SA has 94 initially separation-unsafe scenarios: 3,816 of 5,224 separation pair-seconds continue initial encounters until first clearance, and 1,408 develop later, including re-entries. MA has no initial separation violations; all 3,598 aircraft-pair seconds develop later. MA exposure counts both controlled members of each pair. Minimum observed separation, including initialization at one-second resolution, is **196.5 m SA / 989.9 m MA**.

Restricted-region exposure totals 170/3,253 aircraft-seconds (SA/MA). Initially invalid positions affect 1/27 aircraft and account for 99/2,507 seconds of contiguous initial occupancy. The remaining 71/746 seconds occur on other aircraft. SA has no sector exits; MA has 13 exit events and 645 aircraft-seconds outside the sector. These diagnostics reconcile exactly with native exposure totals.

### Travel efficiency

| Ratio statistic | SA | MA |
|---|---:|---:|
| Travel-time ratio: mean / median | 1.2195 / 1.1244 | 1.1161 / 1.0551 |
| Travel-time ratio: P90 / P95 | 1.5285 / 1.7116 | 1.2696 / 1.4247 |
| Distance-detour ratio: mean / median | 1.1621 / 1.0769 | 1.0825 / 1.0353 |
| Distance-detour ratio: P90 / P95 | 1.3970 / 1.5421 | 1.1947 / 1.3183 |
| Mean speed-related inflation factor | 1.0454 | 1.0283 |

References are cached original-OD obstacle-aware geometric paths using the native 5 km capture tolerance, maximum airspeed and one-second clock. They ignore turning, acceleration and traffic and are **not certified lower bounds**. The ratios are `R_T=T/T_ref`, `R_D=L/L_ref` and `R_V=R_T/R_D`. Undefined references are excluded only from ratios: 2 SA and 44 MA aircraft, leaving 998 and 9,956 valid references. All aircraft remain in safety and completion metrics; nonarrival time ratios describe censored observed flight duration.

### Computational latency

| Decision latency | SA | MA |
|---|---:|---:|
| Recorded decisions | 104,998 | 138,299 |
| Mean / median (s) | 0.234 / 0.225 | 1.100 / 1.285 |
| P95 / P99 (s) | 0.406 / 0.508 | 1.830 / 1.907 |
| Maximum (s) | 0.819 | 2.722 |
| Decisions above 2 s | 0 | 479 (0.346%) |

**Two seconds is a self-imposed computational target, not an official competition requirement.** These are parallel-load measurements, not real-time guarantees. The original search guards are unchanged; hardware and concurrent load can affect candidate sets. Initially unsafe configurations, finite-horizon prediction and limited candidate availability remain limitations. No guaranteed safety or superiority over other controllers is claimed.

### Archived artifacts and reproducibility

This README reflects the completed canonical evaluations and revised final report. The repository files `report/report.pdf`, `report/report.tex` and `results/canonical_report_snapshot/` still preserve the earlier report cutoff (80 MA scenarios). `results/canonical_followup/` is an intermediate snapshot with its own coverage record. **Those archived files have not been replaced by this README-only synchronization and must not be mistaken for the completed benchmark artifacts.** Historical research panels are separate and are not pooled into the results above.

```bash
python scripts/summarize_results.py --out outputs/report_tables
```

This command summarizes the evidence currently archived in the repository; it does not yet regenerate the completed canonical statistics above from the full final records. The final four-page report and complete CSV evidence were delivered separately in the submission package. The archived LaTeX can be compiled with `latexmk -pdf -cd report/report.tex`.

## Demonstration videos

The ten selected native traces are in `examples/demonstrations/`, with source scenario IDs, stream seeds, model hashes and safety outcomes. Submitted-video manifests and prior full-decode verification are in `examples/submitted_video_provenance/`. MP4 binaries are omitted to keep the repository compact.

```bash
python -m pip install -r requirements-videos.txt
python scripts/visualize.py --kind sa
python scripts/visualize.py --kind ma
```

An existing FFmpeg executable on `PATH` (or set through the `FFMPEG` environment variable) can be used instead of installing the optional video dependency.

These regenerate five individual MP4s per track and `videos/SA_demonstration.mp4` / `videos/MA_demonstration.mp4`. Outputs are 1920×1080 at **20 fps**, with 18 seconds per scene and 90 seconds per combined video. Playback is uniform within each scenario, with no interaction-specific slowdown or trajectory interpolation. Every trail uses the actual one-second samples. SA scripted map labels are hidden; MA display labels are indices 1–10. Scripted-only SA safety events are displayed separately. The portable renderer uses the bundled Matplotlib DejaVu font, so it preserves content/timing but does not promise byte-identical MP4s to the original Arial render.

## Source layout and fidelity

| Location | Purpose |
|---|---|
| `src/policy.py` | Public frozen-policy loader and environment factory |
| `src/_frozen/r28_sa_validation/` | Exact R27 scorer/controller; selected SA adapter |
| `src/_frozen/r26_extended_final/` | Exact R19 scorer/controller; selected MA adapter |
| `src/_frozen/r16_hard_navigation/`, `r8_shortest_path/` | Required navigation and exact reference-path construction |
| `src/_frozen/r18_augmented_coordination/` | Native-order predictor, augmentation and fine validation |
| Remaining `src/_frozen/` modules | Required inherited deterministic planning, risk-energy and native observation components |
| `src/_frozen/bluesky-gym/` | Unchanged upstream environment and scoring harness |
| `training/` | Selected-policy PPO training loops, original parameters and selection notes |
| `results/sa/`, `results/ma/` | Compact research and report-cutoff canonical evidence |
| `tests/`, `provenance/` | Parity captures/comparison code and verification records |

Historical internal module names are retained because the controllers inherit numerical methods and inspect their source to construct search generators. These modules are dependencies of the selected policies, not additional supported submission controllers. Shared modules are stored once. Unused experiment runners and neural-policy alternatives were removed. `provenance/source_manifest.json` records original/packaged hashes and every packaging edit. The two selected controller files and neural network implementations are byte-for-byte unchanged.

## Training

Evaluation always loads frozen weights and never trains. See `training/README.md` and `configs/feature_catalog.json` for observations, architecture, energy prior, reward, PPO parameters, stream seeds and checkpoint selection. Optional from-scratch commands write to separate directories:

```bash
python training/train_sa.py --target 4096 --workers 8 --rollout 64 --out training_runs/sa
python training/train_ma.py --target 5120 --workers 2 --rollout 128 --out training_runs/ma
```

No retraining was performed during consolidation. Training is load-sensitive and does not promise reproduction of checkpoint bytes.

## Verification and publication

Run `python scripts/verify_repository.py` for model/source/content integrity. `provenance/verification.json` records checks actually performed, including the moved-copy test, installation, complete native scenarios, source/package comparisons and any limits. The comparison tooling reports candidate-pool or rollout differences explicitly instead of suppressing guard-dependent variability.

Compact original and packaged captures are included, so the comparison can be rechecked without any original experiment directory:

```bash
python tests/compare_captures.py --original tests/fixtures/parity/sa/original --packaged tests/fixtures/parity/sa/packaged --out outputs/sa_parity.json
python tests/compare_captures.py --original tests/fixtures/parity/ma/original --packaged tests/fixtures/parity/ma/packaged --out outputs/ma_parity.json
```

SA matched all 93 candidate pools. MA matched 99 of 100 pools: at 90 simulated seconds, its unchanged time guard stopped after six candidates instead of eight. Both versions selected slot zero. Fixed-input predictions and inference, every selected action, executed native command, one-second trajectory and official metric matched for both full scenarios. This observed match does not remove the general hardware/load limitation.

The standalone repository is [YuhuiZhai/ai4realnet-bluesky-final](https://github.com/YuhuiZhai/ai4realnet-bluesky-final), with public visibility. Its history contains only the consolidated deliverable. Competition submission is a separate action.

Clone the repository:

```bash
git clone https://github.com/YuhuiZhai/ai4realnet-bluesky-final.git
cd ai4realnet-bluesky-final
```

The pretrained models are included in the clone. Follow the installation instructions above, then run `python scripts/verify_repository.py` to check all payload hashes.

## Attribution

Official environment and competition specification: [TU Delft BlueSky-Gym](https://github.com/TUDelft-CNS-ATM/bluesky-gym/tree/AI4REAL-NET-Competition), [competition rules](https://github.com/TUDelft-CNS-ATM/bluesky-gym/blob/AI4REAL-NET-Competition/docs/competition/COMPETITION.md). The simulator is [BlueSky](https://github.com/TUDelft-CNS-ATM/bluesky). Upstream MIT notices are retained; see `LICENSE` and `THIRD_PARTY_NOTICES.md`. Dependency packages retain their own licenses.

