# Frozen candidate-selection policies for BlueSky-Gym

This repository packages the two controllers in the final AI4REALNET competition report: single-aircraft R27 candidate-selection PPO and ten-aircraft R19-C joint candidate-selection PPO. It contains frozen weights, the official native environment, the required deterministic planning components, compact report evidence, and ten representative one-second native trajectories.

The policies build obstacle-aware routes, search heading/speed candidates, qualify candidates with explicit risk and safety checks, and use a masked categorical PPO scorer to choose a candidate. The first ten seconds of the chosen plan are executed. No continuous policy refinement is used. Safety is measured by the official environment; the planner does not guarantee safe outcomes.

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
| SA | R27 categorical candidate-selection PPO | 4,096 | `models/sa_policy.pt` |
| MA | R19-C categorical joint candidate-selection PPO | 5,120 | `models/ma_policy.pt` |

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
python scripts/evaluate.py --kind sa --panel research --episodes 100 --workers 4 --out outputs/research_sa --resume
python scripts/evaluate.py --kind ma --panel research --episodes 100 --workers 4 --out outputs/research_ma --resume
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

## Verified report results

These are the frozen report snapshots, not a claim about the current state of any external evaluation process:

| Panel | Track | Complete scenarios | Arrivals | Safe arrivals | Timeouts |
|---|---|---:|---:|---:|---:|
| Independent research | SA | 100/100 | 99/100 | 81/100 | 1 |
| Independent research | MA | 100/100 | 998/1,000 | 991/1,000 | 2 |
| Canonical report cutoff | SA | 1,000/1,000 | 997/1,000 | 876/1,000 | 3 |
| Canonical report cutoff | MA | **80/1,000, partial** | 793/800 | 788/800 | 7 |

Safe arrival requires arrival with zero separation, restricted-region and sector exposure. All unsuccessful flights remain in denominators. Canonical completed prefixes at the report cutoff were 1,000 SA and 49 MA; the 80 completed MA scenes were not simply the first 80 scenes. Exact IDs and fingerprints are supplied in `results/canonical_report_snapshot/`.

A later read-only MA canonical snapshot is stored separately in `results/canonical_followup/`. Its `coverage.json` records the exact UTC cutoff, completed IDs, contiguous prefix and missing scenarios. It does not replace the report's 80-scene cutoff. `summarize_results.py` also writes a separate `canonical_followup_summary.csv` and verifies its aggregates against that snapshot.

Research mean travel-time ratios are **1.2665 SA / 1.0934 MA**; mean decision times are **0.243 s / 0.691 s**. References are approximate original-origin/destination obstacle-aware geometric paths with native 5 km capture tolerance, maximum native airspeed and one-second rounding. They ignore turning, acceleration and traffic and are not certified lower bounds. Undefined references are excluded only from ratio summaries (99 SA and 996 MA valid aircraft), never from safety or completion metrics.

Rebuild the report tables and numerical outcome claims:

```bash
python scripts/summarize_results.py --out outputs/report_tables
```

This recomputes nine-metric aggregates, cohort ratios, latency distributions, initial-condition exposure, all-ten-safe MA counts, minimum separation, PPO selection frequencies and the reported paired 5,000-resample bootstrap interval. It asserts agreement with the archived aggregate tables. Only the reported deterministic-planner comparison metrics are retained; no alternative controller or checkpoint is distributed. `report/report.pdf` and its LaTeX sources preserve the original report cutoff. Build the PDF, if a TeX distribution with IEEEtran/TikZ is installed, with `latexmk -pdf -cd report/report.tex`.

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

The local repository is prepared independently of the research project's history. No GitHub publication target is configured and nothing is automatically submitted to the competition. To create a new private remote, replace `OWNER/REPOSITORY` with the intended identity and run:

```bash
gh repo create OWNER/REPOSITORY --private --source . --remote origin --push
```

For a deliberately public repository use `--public` instead of `--private`. For an already-created empty remote:

```bash
git remote add origin https://github.com/OWNER/REPOSITORY.git
git push -u origin main
```

Do not point `origin` at the upstream simulator repository. No force push is needed.

## Attribution

Official environment and competition specification: [TU Delft BlueSky-Gym](https://github.com/TUDelft-CNS-ATM/bluesky-gym/tree/AI4REAL-NET-Competition), [competition rules](https://github.com/TUDelft-CNS-ATM/bluesky-gym/blob/AI4REAL-NET-Competition/docs/competition/COMPETITION.md). The simulator is [BlueSky](https://github.com/TUDelft-CNS-ATM/bluesky). Upstream MIT notices are retained; see `LICENSE` and `THIRD_PARTY_NOTICES.md`. Dependency packages retain their own licenses.
