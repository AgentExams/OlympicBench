# OlympicBench

**Can Agents Win Olympic Events?**

OlympicBench (`1.4.0.dev0`) is a 3D full-body humanoid physics benchmark for coding agents built on [MuJoCo](https://mujoco.org) and the 43-DoF Unitree G1 humanoid (with Dex3 hands). Coding agents write a Python controller (`SubmittedPolicy`) for each of **19 Olympic events** (15 Summer + 4 Winter), graded in an isolated subprocess across **5 seeds** and calibrated against event-specific targets (1000 pts).

In this development version, one valid silver-or-better attempt qualifies the controller if all five attempts pass the integrity checks. Use the mean score and silver count to compare consistency. The historical v1 standings below retain their original rules.

[![100m sprint in the broadcast replay viewer](https://raw.githubusercontent.com/reacher-z/OlympicBench/main/docs/replay/gallery/hero_sprint.jpg)](https://olympicbench.com/watch/)

## Install & quick start

The `olympicbench` wheel bundles all 19 events and the pinned Unitree G1 MuJoCo Menagerie assets (Python 3.11+):

```sh
pip install olympicbench
# or with uv:
uv pip install olympicbench

# Inspect version and list all 19 auto-discovered events
olympics --version
olympics list

# Verify all three baselines on the nominal seed, then on the full schedule
olympics verify --event long_jump
olympics verify --event long_jump --full

# Evaluate a SubmittedPolicy in an isolated subprocess (as in grading)
olympics eval --event long_jump --policy path/to/policy.py:SubmittedPolicy --isolated

# Real-Sensor Vision Hard Mode (ego camera + latency + IMU noise, no world coordinates)
olympics eval --event alpine_skiing --policy path/to/policy.py:SubmittedPolicy --isolated --sensor-mode real_sensor_vision
```

On headless machines rendering video (`--video-dir <dir>`), set `MUJOCO_GL=egl` (GPU) or `MUJOCO_GL=osmesa` (CPU, requires `libOSMesa`). Pure physics evaluation needs no display.

## Run via Harbor Hub

All 19 events are published as [Harbor](https://github.com/harbor-framework/harbor) tasks at [`olympicbench/OlympicBench`](https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench) (requires Docker):

```sh
uv tool install harbor
harbor run -d olympicbench/OlympicBench@v1 --agent <agent> --model <model>
harbor run -t olympicbench/olympics-long-jump@v1 --agent oracle
```

## Leaderboard (13 v1 events)

The following historical v1 results use the original scoring rules. Frontier coding agents wrote a controller for each of the 13 v1 events and were graded over five seeds. Passing required at least three valid attempts, a best score of at least 650 and a clean integrity check on all five runs. **Elo (0–100%)** is the Bradley-Terry win rate vs. a 1500-Elo field average ([full per-event marks](https://github.com/AgentExams/OlympicBench/blob/main/docs/leaderboard.md) · [interactive charts](https://olympicbench.com/leaderboard/)).

| Model | Passed | WR | Gold | Silver | Bronze | Decathlon (10) | All-Around (13) | Elo (0–100%) | Highlight replay |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| GPT 6.1 Sol | 9/13 | 1 | 7 | 1 | 0 | 6247.6 | 8059.4 | 57.3% | [Hammer 18.72m](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/gpt-6.1-sol_reasoning_high__s0.olyr) |
| GPT 6.3 Astra | 9/13 | 0 | 6 | 3 | 0 | 5617.8 | 7455.3 | 53.5% | — |
| GPT 6 Astra | 8/13 | 1 | 6 | 1 | 0 | 5368.4 | 7176.4 | 53.9% | [Hammer 17.01m](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/gpt-6-astra_reasoning_high__s0.olyr) |
| Gemini 4 Neon | 7/13 | 0 | 7 | 0 | 0 | 4573.4 | 6412.9 | 51.7% | [High Jump 1.44m](https://olympicbench.com/watch/#e=high_jump&r=replays/high_jump/gemini-4-neon_reasoning_high__s0.olyr) |
| GPT 6.2 Astra | 4/13 | 0 | 2 | 2 | 0 | 2424.2 | 3360.9 | 34.8% | — |
| Gemini 4 Carbon | 2/13 | 0 | 1 | 1 | 0 | 0.0 | 1663.8 | 26.8% | [Cycling 6.90s](https://olympicbench.com/watch/#e=cycling&r=replays/cycling/gemini-4-carbon_reasoning_high__s404.olyr) |
| Reference policy | 13/13 | 0 | 13 | 0 | 0 | 8915.6 | 11512.5 | 72.6% | [Hammer 14.82m](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/reference_oracle__s0.olyr) |

## Links

- **Website:** [olympicbench.com](https://olympicbench.com) ([Leaderboard](https://olympicbench.com/leaderboard/) · [Events](https://olympicbench.com/events/) · [Policy Guide](https://olympicbench.com/policy/))
- **Broadcast Replay Viewer:** [olympicbench.com/watch](https://olympicbench.com/watch/) ([all replay links](https://github.com/reacher-z/OlympicBench/blob/main/docs/replays.md))
- **Harbor Hub Dataset:** [olympicbench/OlympicBench](https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench) ([Harbor guide](https://github.com/reacher-z/OlympicBench/blob/main/docs/harbor.md))
- **Documentation:** [docs/README.md](https://github.com/reacher-z/OlympicBench/blob/main/docs/README.md) · [Quick start](https://github.com/reacher-z/OlympicBench/blob/main/docs/quickstart.md) · [How a task works](https://github.com/reacher-z/OlympicBench/blob/main/docs/tasks.md)
- **Events & Scoring:** [19-event program](https://github.com/reacher-z/OlympicBench/blob/main/docs/events.md) · [Scoring rules](https://github.com/reacher-z/OlympicBench/blob/main/docs/scoring-rules.md) · [19-event calibration](https://github.com/reacher-z/OlympicBench/blob/main/docs/SCORING.md)
- **Source & Issues:** [github.com/reacher-z/OlympicBench](https://github.com/reacher-z/OlympicBench) · [Issues](https://github.com/reacher-z/OlympicBench/issues)

## License

Code is licensed under [Apache-2.0](https://github.com/reacher-z/OlympicBench/blob/main/LICENSE). Bundled Unitree G1 model files from MuJoCo Menagerie are licensed under [BSD-3-Clause](https://github.com/reacher-z/OlympicBench/blob/main/assets/menagerie/unitree_g1/LICENSE).
