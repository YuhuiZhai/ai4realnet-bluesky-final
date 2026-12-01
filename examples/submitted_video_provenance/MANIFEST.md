# Final competition demonstration manifest

Ten 1080p H.264 MP4 clips, 18 seconds each; two combined videos, 90 seconds each. Each clip has a 1.5-second scenario preview, 14.5 seconds of constant-rate native playback and a 2-second outcome card. All videos remain at 20 fps. Playback acceleration is constant within each scenario; it differs between scenarios to retain the same clip duration. No encounter is manually slowed.

Source streams: SA R28 fresh official-generator evaluation, seed **92812001**, frozen **R27 / 4,096 transitions**; MA R26 fresh official-generator evaluation, seed **87126001**, frozen **R19-C / 5,120 transitions**. No new simulation or training. These successful behavior examples are selected demonstrations, not aggregate performance claims.

SA scripted-aircraft labels are hidden on the map; their speed-table entries remain available. MA aircraft use numeric indices 1-10 throughout the map, endpoint labels, speed table and onscreen descriptions (for example, KL001 becomes 1 and KL0010 becomes 10). Native record identifiers are preserved in the source data and provenance. Playback timestamps and 20 fps are unchanged by this label edit.

| Track / scenario ID | Demonstrated behavior | Arrivals / safe | Duration (sim s) | Minimum separation (km) | Video |
|---|---|---:|---:|---:|---|
| MA-87126001-0036 | Cooperative head-on resolution | 10/10 | 1469 | 13.426 | [MA_01_scenario_0036.mp4](MA_01_scenario_0036.mp4) |
| MA-87126001-0040 | Ten flights around restricted regions | 10/10 | 1165 | 12.041 | [MA_02_scenario_0040.mp4](MA_02_scenario_0040.mp4) |
| MA-87126001-0037 | Staggered crossing passage | 10/10 | 1145 | 12.505 | [MA_03_scenario_0037.mp4](MA_03_scenario_0037.mp4) |
| MA-87126001-0008 | Spatial and temporal adjustments | 10/10 | 1077 | 13.523 | [MA_04_scenario_0008.mp4](MA_04_scenario_0008.mp4) |
| MA-87126001-0020 | Congested scenario: ten safe arrivals | 10/10 | 2436 | 10.642 | [MA_05_scenario_0020.mp4](MA_05_scenario_0020.mp4) |
| SA-92812001-0040 | Restricted-region navigation | 1/1 | 1182 | 13.198 | [SA_01_scenario_0040.mp4](SA_01_scenario_0040.mp4) |
| SA-92812001-0093 | Head-on conflict avoidance | 1/1 | 775 | 13.832 | [SA_02_scenario_0093.mp4](SA_02_scenario_0093.mp4) |
| SA-92812001-0012 | Speed reduction near traffic | 1/1 | 1177 | 13.343 | [SA_03_scenario_0012.mp4](SA_03_scenario_0012.mp4) |
| SA-92812001-0096 | Combined heading and speed changes | 1/1 | 729 | 13.306 | [SA_04_scenario_0096.mp4](SA_04_scenario_0096.mp4) |
| SA-92812001-0060 | Recovery through dense traffic | 1/1 | 1443 | 11.724 | [SA_05_scenario_0060.mp4](SA_05_scenario_0060.mp4) |

All selected controlled flights have zero native separation, restricted-region and sector violations. SA counts concern the controlled aircraft; script-only conflicts and scripted restricted occupancy are separately reported onscreen. MA duration is time to the last arrival. Separation uses the native deterministic geographic calculation and the 9.26 km threshold. TAS is in m/s; headings are native degrees; all playback clocks refer to simulated seconds.

Speed labels describe realized behavior, not proof of incremental PPO benefit. The SA speed example records 133.3 to 112.4 m/s from 560-620 s at nearly constant heading. The MA crossing example records KL006 and KL005 passing the same realized path intersection around 578 s and 680 s; this is observed order, not a claim about learned intent.

Frame selection uses a uniform simulated-time grid rounded to the nearest native integer-second record (at most 0.5 s sampling quantization). Focus intervals affect aircraft highlighting only, never playback speed. All one-second points are retained in trails. Trajectories and recorded airspeeds are neither smoothed nor synthesized. The dashed reference in SA-0040 comes from its saved approximate geometric benchmark.

## Checkpoint verification

- SA SHA-256: `5443e398454cfec8aba1b732850ab188420420b92939b00a45051efb11e1b85a`
- MA SHA-256: `6b50244908b764ce53f113f0cf550d50686e9aa6dd5ac842e58d85d29a27a934`

Both source and packaged checkpoints match `configuration/policies.json` and the final submission SHA-256 manifest. Each selected native evaluation records the same model hash; controller, environment and policy source hashes match the frozen packaged runtime.

## Video verification

All 12 videos decode end to end. Every individual has 360 frames at 20 fps; each combined video has 1,800 frames at 20 fps. The decoded combined-frame hashes exactly match the five distinct individual clips in order. Every motion timestamp is verified against the uniform native-time mapping. Text bounds are checked during rendering; decoded title, interaction and outcome frames are used for visual QA. Native safety totals and minimum separation are reconciled before rendering.

Combined videos: [SA_demonstration.mp4](SA_demonstration.mp4), [MA_demonstration.mp4](MA_demonstration.mp4). Detailed paths, native-file hashes, per-frame timestamps and focus intervals are in [demonstration_manifest.json](demonstration_manifest.json); decode and source checks are in [verification.json](verification.json). Saved native evidence is under `../evidence/demonstrations/`.

The existing ZIP is not rebuilt or submitted by this video task; deliverables are in the final submission directory.

Measured maneuver and crossing evidence: [behavior_evidence.json](behavior_evidence.json). SA script-only separation exposure totals (pair-seconds): episode 0040: 579, episode 0093: 1510, episode 0012: 282, episode 0096: 230, episode 0060: 274. These are shown separately from the controlled aircraft's zero exposure.

Alternate filename for the verified MA reel with numeric aircraft labels 1-10: [MA_demonstration_numeric_labels.mp4](MA_demonstration_numeric_labels.mp4). This is byte-identical to the current MA_demonstration.mp4.
