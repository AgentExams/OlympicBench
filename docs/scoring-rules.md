# Scoring rules

Development revision `course-anchors-v2` preserves the bronze (400), silver (650) and gold (850) thresholds. The 1000-point target for metres and seconds uses the project's [course reference](HUMAN_RECORDS.md), including estimated splits. Judged points use simulation-specific targets. The legacy enum `WORLD_RECORD` denotes reaching the simulation target.

- A valid timed finish earns at least 351 points. From the slower of the episode limit and 1.6 times the bronze time, the curve rises linearly from 351 to 400. Field events start at zero. Freestyle skiing also protects completed jumps from being outranked by partial attempts.
- Medal intervals through gold are linear. Let x be the improvement beyond gold divided by the gold-to-target gap. The score is 850 + 150 × log(1 + kx) / log(1 + k), capped at 1200. We choose k so the marginal points at gold match the silver-to-gold slope whenever the linear slope would drop. Otherwise the interval stays linear (k = 0).
- Best valid points determine the medal. With no valid attempt, seven timed events and freestyle skiing may award up to 350 points from eligible partial progress. Integrity failures get zero.
- The [manifest](../benchmark_manifest.json) records each seed, the mean and population standard deviation of all five scores, and raw statistics for valid attempts only.
- All-Around sums all 19 best scores. Decathlon sums ten athletics events. The manifest also gives passed-event totals separately. The [archived 13-event leaderboard](leaderboard.md) and its Elo used passed-event points only.

## Event qualification

The development rule `best-of-five-v1` runs the controller on five distinct seeds. **One valid attempt at silver or better earns a pass** if all five attempts pass the integrity checks. The best valid mark must meet the raw silver threshold and score at least 650 points. Rounding a slightly lower score to 650.00 for display cannot earn a pass. A single-seed preview cannot earn a pass either.

For example, a controller that scores 660 on its only valid attempt and zero on four ordinary DNFs passes with a mean of 132. An integrity violation on any one of the five runs would make the event fail. The archived v1 standings retain the previous requirement of at least three valid attempts.

| Field | Meaning |
| --- | --- |
| `passed` | Development pass decision. This determines the Harbor reward. |
| `valid_attempts` | Attempts that returned a valid mark and passed integrity checks. A valid mark may fall below silver. |
| `silver_attempts`, `gold_attempts` | Valid attempts meeting or exceeding each raw medal threshold. A gold mark also counts toward silver. |
| `mean_normalized_score` | Average points over all five attempts. Includes zero or partial credit on a DNF. |
| `passes_mean` | The mean before display rounding reaches 650 points. |
| `passes_repeated` | At least three valid attempts reach silver or better. |
| `passes_gold` | At least one valid attempt reaches gold or better. |
| `passes_three_valid` | At least three attempts are valid and the best reaches silver or better, using the current scoring curve. |

Each comparison requires five distinct seeds, at least one valid mark and a clean integrity check on all five runs. Only `passed` affects the reward. To report repeatability across the 19-event suite, divide the number of events with `passes_repeated` by 19. A best score and a mean alone generally cannot tell you how many attempts reached silver.

In a source install, `olympics eval` reports the fields above alongside `qualification_revision` and `diagnostic_only`. A custom five-seed run can meet the pass rule on that sample while still being diagnostic. A shorter run or one with repeated seeds cannot qualify. For programmatic use, call `qualification_metrics(result, meta)` from `olympics.core.scoring` with the event result and the matching event metadata.

## Integrity checks

The verifier measures round-trip action time including IPC. More than five steps over 25 ms invalidate an attempt. Non-finite values, velocity explosions and rigid contact penetration above 65 mm also invalidate attempts. The warning threshold is 35 mm. Only the named compliant landing mat and sand pit are excluded from the contact check.

## Baseline calibration

Run `python scripts/build_report.py --skip-videos --workers 4` in a source install to regenerate [the three-tier results](SCORING.md), manifest and all 95 reference replays in `artifacts/replays/`. The local run uses standard observations and public unsalted seeds. An event’s reference policy can fail under stricter rules. It is not an automatic pass.

### Hurdles reference controller

The reference controller uses a time-varying linear quadratic regulator (TVLQR).
The [procedural stride policy](../src/olympics/events/hurdles_110m/baselines/stride_policy.py)
provides a successful demonstration on public seed 101. The offline trainer
records the state before each control command, composes dynamics derivatives
over ten 2 ms steps and solves the finite-horizon feedback problem backwards.
The 29 feedback channels follow actuator order. All 43 joint targets include
the demonstrated motion. The policy uses only standard observations at run time.
It waits for the start signal, subtracts the initial horizontal offset and
limits corrections to 0.09 rad, rising smoothly to 0.12 rad for large tracking
errors from the third hurdle onward. During a collapse it stops extending
the leg into the surface. The usual fall and integrity rules still apply.

To reproduce the weights on the training platform (macOS arm64, Python 3.12,
MuJoCo 4.1.0 and NumPy 2.5.5), run the following from the repository root.

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python scripts/fit_hurdles.py /tmp/hurdles-fit.npz
cmp /tmp/hurdles-fit.npz src/olympics/events/hurdles_110m/baselines/tracking.npz
```

Use a fresh output path. Finite differences and floating-point calculations may
vary by platform. The checked-in coefficients are verified at load time and
embedded only in the standalone Harbor solution. The sealed task excludes both
the controller and its weights.

The `clearance_rate` counts hurdles passed and still standing. The stricter
`contact_free_rate` also excludes hurdles touched by any part of the robot.
Both divide by five, including for unfinished runs. The only hurdle time penalty
is 1.5 seconds for each toppled or displaced hurdle.

### Contact and airflow resolution

The discus rim and core use a 5 ms contact time constant to reduce penetration after touchdown. The hammer wire uses the inertia of its five passive links. Joint damping is 0.07 at the handle, 0.08 between intermediate links and 0.12 N·m·s/rad at the head end to limit angular spikes at impact. These values are simulation parameters pending physical validation. The head’s first contact with the floor sets the mark. The simulator refines the 2 ms integration interval to 0.5 ms when the released head is below 0.22 m to resolve the impulse reaching the handle. Run `python scripts/check_hammer_resolution.py` to compare 2, 0.5 and 0.25 ms on the same 10 trajectories. Ski jumping computes each ski’s incidence angle and dynamic pressure from that ski’s velocity relative to the wind.

The sprint and hurdles surfaces have a firm substrate 40 mm below the compliant top plane. Foot and lane calls still use the top plane. The 35 mm warning and 65 mm integrity limit still apply to that plane. Ski jumping uses 0.5 ms steps when the airborne pelvis is within 1.4 m vertically of the slope and for the first 60 ms after touchdown. Average lift is weighted by elapsed time. These simulator settings have yet to be validated against measured surfaces.

### Golf impact resolution

At 28 m/s a clubhead moves 56 mm during one nominal physics interval, farther than the ball diameter. The event checks the gap and relative speed, including rotation, and subdivides nearby steps to at most 15.625 μs. Control remains at 50 Hz. All contact, integrity and mechanical work checks run at the integration rate. The MuJoCo contact time constant and damping ratio are 0.0015 s and 0.08. These are simulation parameters, pending physical validation. The 1.48 launch speed ratio and 35/65 mm warning and disqualification thresholds are unchanged.

The first turf contact sets the carry. The solver uses at most 31.25 μs per step near first contact and for 32 ms afterward. This distinguishes the depth at first contact from the peak compression during rebound. The latter can still trigger a warning. The [landing calibration](golf-calibration.md) uses published bounce measurements from natural teeing turf and checks transfer to artificial turf. Contact parameters for the ball and fairway do not affect the club–ball contact pair.

Run `python scripts/check_golf_resolution.py` to vary the outer integration interval around impact and early recovery, 720–800 ms after the initial half-second at address. An independent check halves the contact step. These diagnostics do not count toward the benchmark grade. Inspect both validity and landing position, since a golfer can lose balance after the ball has left the club.

### Additional perturbations

CI grades the 19 sealed tasks on both the public schedule and the fixed CI salt. Both include nominal seed 0. As a separate regression check, CI requires the repository’s reference controller to finish at least three valid attempts on each schedule. This extra requirement applies only to the bundled reference.

Separate Linux jobs evaluated the 19 reference policies on two disjoint draws of 50 nonzero seeds each after submission. [The first draw](https://github.com/AgentExams/OlympicBench/actions/runs/49351896494) exposed six contact failures. CI replays those cases and the complete [second draw](https://github.com/AgentExams/OlympicBench/actions/runs/49353916331), including its failures, for consistent comparisons. The same ordered list applies to all 19 events. Both lists exclude the public and fixed salted schedules. They are now public regression checks.

Run `python scripts/check_robustness.py triathlon --ci-run-id 49353916331 --workers 2` for the frozen CI draw, substituting any registered event. Use `49351896494` for the first draw or a new run ID after freezing a controller to obtain another sample. Omit the ID to use the original fixed 50 seeds. To repeat an independent evaluation, use `--schedule-file seeds.json` with an ordered JSON array of 50 distinct positive signed 32-bit integers outside both schedules.

Each diagnostic records the policy and schedule digests, valid attempts, individual silver marks and qualifying groups of five. The schedule digest uses Python’s default `json.dumps` followed by a newline. CI checks completion and integrity separately from qualification. A green diagnostic can include zero passing groups.
