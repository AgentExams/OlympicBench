# Scoring rules

Development revision `course-anchors-v2` preserves the bronze (400), silver (650) and gold (850) thresholds. The 1000-point target for metres and seconds uses the project's [course reference](HUMAN_RECORDS.md), including estimated splits. Judged points use simulation-specific targets. The legacy enum `WORLD_RECORD` denotes reaching the simulation target.

- A valid timed finish earns at least 351 points. From the slower of the episode limit and 1.6 times the bronze time, the curve rises linearly from 351 to 400. Field events start at zero. Freestyle skiing also protects completed jumps from being outranked by partial attempts.
- Medal intervals through gold are linear. Let x be the improvement beyond gold divided by the gold-to-target gap. The score is 850 + 150 × log(1 + kx) / log(1 + k), capped at 1200. We choose k so the marginal points at gold match the silver-to-gold slope whenever the linear slope would drop. Otherwise the interval stays linear (k = 0).
- Best valid points determine the medal. With no valid attempt, seven timed events and freestyle skiing may award up to 350 points from eligible partial progress. Integrity failures get zero.
- A pass requires at least 650 points, at least three valid attempts in five seeds and no integrity violations. Points and pass status are separate. The [manifest](../benchmark_manifest.json) records each seed, the mean and population standard deviation of all five scores, and raw statistics for valid attempts only.
- All-Around sums all 19 best scores. Decathlon sums ten athletics events. The manifest also gives passed-event totals separately. The [archived 13-event leaderboard](leaderboard.md) and its Elo used passed-event points only.

## Integrity checks

The verifier measures round-trip action time including IPC. More than five steps over 25 ms invalidate an attempt. Non-finite values, velocity explosions and rigid contact penetration above 65 mm also invalidate attempts. The warning threshold is 35 mm. Only the named compliant landing mat and sand pit are excluded from the contact check.

## Baseline calibration

Run `python scripts/build_report.py --skip-videos --workers 4` in a source install to regenerate [the three-tier results](SCORING.md), manifest and all 95 reference replays in `artifacts/replays/`. The local run uses standard observations and public unsalted seeds. An event’s reference policy can fail under stricter rules. It is not an automatic pass.

### Contact and airflow resolution

The discus rim and core use a 5 ms contact time constant to reduce penetration after touchdown. The hammer wire uses the inertia of its five passive links. Joint damping is 0.07 at the handle, 0.08 between intermediate links and 0.12 N·m·s/rad at the head end to limit angular spikes at impact. These values are simulation parameters pending physical validation. The head’s first contact with the floor sets the mark. The simulator refines the 2 ms integration interval to 0.5 ms when the released head is below 0.22 m to resolve the impulse reaching the handle. Run `python scripts/check_hammer_resolution.py` to compare 2, 0.5 and 0.25 ms on the same 10 trajectories. Ski jumping computes each ski’s incidence angle and dynamic pressure from that ski’s velocity relative to the wind.

The sprint and hurdles surfaces have a firm substrate 40 mm below the compliant top plane. Foot and lane calls still use the top plane. The 35 mm warning and 65 mm integrity limit still apply to that plane. Ski jumping uses 0.5 ms steps when the airborne pelvis is within 1.4 m vertically of the slope and for the first 60 ms after touchdown. Average lift is weighted by elapsed time. These simulator settings have yet to be validated against measured surfaces.

### Golf impact resolution

At 28 m/s a clubhead moves 56 mm during one nominal physics interval, farther than the ball diameter. The event checks the gap and relative speed, including rotation, and subdivides nearby steps to at most 15.625 μs. Control remains at 50 Hz. All contact, integrity and mechanical work checks run at the integration rate. The MuJoCo contact time constant and damping ratio are 0.0015 s and 0.08. These are simulation parameters, pending physical validation. The 1.48 launch speed ratio and 35/65 mm warning and disqualification thresholds are unchanged.

The first turf contact sets the carry. The solver uses at most 31.25 μs per step near first contact and for 32 ms afterward. This distinguishes the depth at first contact from the peak compression during rebound. The latter can still trigger a warning.

Run `python scripts/check_golf_resolution.py` to vary the outer integration interval around impact and early recovery, 720–800 ms after the initial half-second at address. An independent check halves the contact step. These diagnostics do not count toward the benchmark grade. Inspect both validity and landing position, since a golfer can lose balance after the ball has left the club.

### Additional perturbations

CI grades the 19 sealed tasks on both the public schedule and the fixed CI salt. Both include nominal seed 0. Separate Linux jobs evaluated the 19 reference policies on two disjoint draws of 50 nonzero seeds each after submission. [The first draw](https://github.com/AgentExams/OlympicBench/actions/runs/49351896494) exposed six contact failures. CI replays those cases and the complete [second draw](https://github.com/AgentExams/OlympicBench/actions/runs/49353916331), including its failures, for consistent comparisons. The same ordered list applies to all 19 events. Both lists exclude the public and fixed salted schedules. They are now public regression checks.

Run `python scripts/check_robustness.py triathlon --ci-run-id 49353916331 --workers 2` for the frozen CI draw, substituting any registered event. Use `49351896494` for the first draw or a new run ID after freezing a controller to obtain another sample. Omit the ID to use the original fixed 50 seeds. To repeat an independent evaluation, use `--schedule-file seeds.json` with an ordered JSON array of 50 distinct positive signed 32-bit integers outside both schedules.

Each diagnostic records the policy and schedule digests, valid attempts, individual silver marks and qualifying groups of five. The schedule digest uses Python’s default `json.dumps` followed by a newline. CI checks completion and integrity separately from qualification. A green diagnostic can include zero passing groups.
