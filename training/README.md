# Selected-policy training reproducibility

`train_sa.py` and `train_ma.py` preserve the original selected-policy rollout and PPO optimization logic. Packaging edits change imports/output locations, create the original zero-residual architecture from its seed, and replace expired historical wall-clock cutoffs. The original collected training configurations and progress are retained as JSON. Retraining is optional and is not part of frozen-weight verification.

## Observations and actions

There are at most eight candidates. SA global state has 135 features (15 ownship features plus ten 12-feature nearest-traffic blocks); each candidate has 25 features. MA state has 283 features (123 base geometry/traffic features plus sixteen 10-feature auxiliary slots); candidates have 405 features (21 aggregate plus sixteen 24-feature aircraft blocks). MA has ten active aircraft and six padded slots; three entries of each 24-entry candidate block are reserved zeros. Features are normalized, clipped to [-10,10], sanitized and zero padded. Availability masks and energy priors are separate inputs. Exact ordered features are in `configs/feature_catalog.json` and the unchanged controller constants.

Both networks use state layers 64/64, a shared 64-unit candidate encoder, residual scorer 128→64→1, and critic 129→64→1. Hidden activations are tanh. Critic output scale is 10. State/candidate encoders are shared with the critic. The residual output starts at zero. SA and MA have separate parameters; no shared learned weights are implied.

The categorical logit is energy prior plus residual. The incumbent/first-qualified candidate gets 0.05; other candidates get the negative nonnegative energy gap divided by max(10, median absolute gap), clipped to [0,3]. The gap uses the original search incumbent even when SA fine validation rejects it. MA uses its competitive shortlist to compute the scale; SA uses coarse-safe candidates. Deployment uses masked argmax. Training samples. One valid candidate is forced; an empty pool executes the inherited deterministic safety fallback. Empty-pool fallback can be unsafe.

## Candidate construction and qualification

The unchanged planning dependencies provide geometry, obstacle-aware navigation, explicit risk energy, heading/speed libraries, coordinated MA search, and native-order prediction. SA uses a 180 s horizon; MA uses 120 s. Navigation clearance is 600 m. Ordinary search has a 256-evaluation cap with up to 64 augmentation evaluations, and wall-clock guards at 1.65/1.78 s. Up to eight qualified candidates reach PPO. Fine validation requires sector containment, obstacle clearance above 500 m plus the turn/acceleration chord reserve, and 11 km predicted separation. MA checks closest approach along each one-second relative chord; SA checks one-second points against current-velocity traffic. These finite-horizon checks do not guarantee realized safety.

## Reward and PPO

The training reward is the realized increment

```text
-.01 * aircraft_seconds
- separation_aircraft_seconds - restricted_aircraft_seconds - outside_sector_aircraft_seconds
+ 2 * arrivals - 20 * nonarrivals_at_native_episode_end
+ .99 * Phi(next) - Phi(current)
Phi = -.01 * sum(min(remaining_feasible_distance_m, 400000)) / 165.5846750214427
```

Terminal potential is zero. Native 3,000 s timeouts are terminal; ordinary rollout cuts bootstrap. Reported native reward is separate from this shaped training reward.

Adam learning rate 0.0003, epsilon 1e-5; discount .99; GAE .95; PPO clip .2; six epochs; minibatches 128; entropy coefficient .01; value coefficient .5; gradient norm cap .5. Critic squared error is divided by 100. Advantages normalize over multiple-choice transitions. Forced decisions train the critic but contribute no actor/entropy gradient. Optimization reuses the exact recorded candidate tensors and masks; search is not repeated inside PPO updates.

## Streams and selection

SA: policy seed 2701, eight workers, 64 steps/worker; streams 92701001 + 10000×worker index. Selected checkpoint: 4,096 optimized transitions, 34 completed training episodes and eight unfinished workers. Development stream 92702001 and research stream 92812001 are distinct. The final R28 selection explicitly evaluated and retained R27's trained terminal 4,096-step checkpoint. This superseded R27's earlier three-scenario validation selection of the zero-step prior. R28 did not train another model. Its research panel informed final system selection: it is independent of training, but is not an untouched post-selection holdout. No earlier or later checkpoint is included.

MA: policy seed 1901, two workers, 128 steps/worker; training streams 70199001 and 70209001. The original bounded run collected 5,864 joint decisions and 39 complete episodes. The 5,120-step checkpoint was selected using development scenarios MA13 and MA20, before the independent research stream 87126001. Eligible learned checkpoints required at least one PPO update. Ranking maximized safe arrivals, then arrivals, then minimized exposure, system flight time and transition count. The selected checkpoint had 20/20 safe arrivals, zero exposure and 28,569 system flight-seconds on those two scenes. Environment decisions are counted once per joint action, not ten times for ten aircraft. The standalone default stops at 5,120 steps; reproducing the later collected rollout count is not needed to evaluate the selected checkpoint.

The historical SA environment had a later logging-only correction clearing `last_summary` on reset. The selected controller and scorer remain identical. Source manifests distinguish the training-era environment hash from the final evaluation adapter. Runtime search guards, process scheduling and hardware prevent a promise of bitwise-identical retraining.

Commands are listed in the root README. Outputs never overwrite `models/`. `AIRSPACE_TRAIN_STOP` optionally supplies an ISO UTC deadline; otherwise training stops at the transition target. Training entry points were inspected and syntax/import checked, but no training job was executed during consolidation.
