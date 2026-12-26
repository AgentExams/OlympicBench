# Golf landing response and swing feedback

The carry mark remains the ball’s first contact with the fairway. The bounce that follows matters for physical integrity and for the recorded motion. The controller reads the measured clubhead position and velocity during the downswing. It adjusts its shoulder, elbow and wrist targets, adds a smaller torso adjustment near impact, then blends its recovery according to pelvis pitch rate. It never reads the evaluation seed. All runs use the 80 m silver line and 120 m gold line. The 1.48 speed ratio and 35/65 mm contact limits are unchanged.

## Empirical reference

We used the data supplement to [Biber, Jones, Champneys, Green and Szalai, *Measurements and linearized models for golf ball bounce on a green* (2023)](https://doi.org/10.1007/s12283-023-00442-4). The [second supplement](https://static-content.springer.com/esm/art%3A10.1007%2Fs12283-023-00442-4/MediaObjects/12283_2023_442_MOESM2_ESM.zip) is a small ZIP of tabular measurements. The article is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository contains derived statistics and a checker. No videos or measurement files are required to run the event.

Campaign B contains 693 natural teeing-turf bounces. Translation is converted from ball radii per second to m/s using a 21.35 mm radius. Positive backspin maps to negative angular velocity about world y in the x–z plane. For the regression we used 499 rows. The other 194 fall in the downward-speed intervals [4,6), [12,14), [20,22) and [28,30) m/s. Entire speed bands were excluded from fitting. These are internal checks on a known study. The campaign’s overall distributions were inspected during development. The measurement rows include repeats, so the counts do not imply independent hardware settings.

Campaign A comprises 330 measurements on artificial turf. It tests transfer across surfaces. A teeing surface is only a proxy for a fairway. Neither campaign measures this robot, its club, its flight model or the actual benchmark environment.

## Contact law

The ball and fairway use a dedicated MuJoCo contact pair. A 1.5 ms time constant limits numerical compression. We estimated normal damping from pre-contact downward speed using a bounded quadratic function. An interpolated MuJoCo response over speed and damping was fitted to measured outgoing vertical speed by robust least squares. The resulting coefficients were 0.250616 and 0.00065414 s²/m². The runtime uses rounded values and caps the damping ratio at 0.98.

The measured horizontal attenuation was fitted to an exponential in normal impulse per unit mass. During contact the previous normal load supplies an increment of that impulse. The extra force opposes horizontal translation and the extra torque opposes spin. The slide coefficient is 0.0575 s/m. The solver friction 0.04 and spin loss 0.12 s/m were selected using the fit subset as engineering parameters. The drag acts on velocity without overwriting the state. The probe isolates the contact pair and does not apply the event’s pass gates. In particular, the lab sample includes spins outside the benchmark’s full-body velocity limits.

## Evidence and limitations

Run the checker from an installed checkout after saving the linked ZIP locally.

```sh
python scripts/check_golf_turf.py --fit /path/to/12283_2023_442_MOESM2_ESM.zip
python scripts/check_golf_resolution.py
python -m pytest tests/events/test_golf_turf.py tests/events/test_golf_drive.py
```

The checker verifies the input SHA-256 before loading numeric data. The [reference results](calibration/golf-turf.json) were generated on MuJoCo 4.1.0. Each column reports root mean squared error against the measured outgoing quantity.

| Evaluation | Horizontal m/s | Vertical m/s | Spin rad/s | Maximum simulated compression mm |
|---|---:|---:|---:|---:|
| Natural, 194 rows, prior model | 12.382 | 2.790 | 524.84 | 80.33 |
| Natural, 194 rows, calibrated | 1.744 | 1.292 | 298.18 | 14.08 |
| Natural, same rows, half step | 1.748 | 1.293 | 298.43 | 14.38 |
| Artificial, 330 rows, prior model | 8.229 | 6.818 | 453.00 | 108.84 |
| Artificial, 330 rows, calibrated | 4.530 | 5.347 | 345.84 | 20.41 |

Peak compression is a simulation diagnostic. The dataset measures outgoing velocity and spin, not penetration. Residual spin error is large and the vertical error grows on artificial turf. Report these limits alongside any change in reference scores. We use a separate full-event check for first-contact timing, score stability, fouls and integrity. The physical calibration alone cannot establish the benefit of a controller change.

## Paired reference runs

After freezing the controller and contact model we used three reserved sets of 50 nonzero seeds. The first list was drawn before the controller search. The other two were drawn after the freeze, before grading. We compared the new implementation with [8573d2c](https://github.com/AgentExams/OlympicBench/commit/8573d2c240d7387f1ee2724295cd3db1bfc51e3b) on the same ordered seeds, in isolated standard mode on macOS arm64 with MuJoCo 4.1.0. Both the controller and landing law changed, so these results describe their combined effect.

| Schedule | Valid, old → new | Silver or better, old → new | Attempts with warnings, old → new |
|---|---:|---:|---:|
| [A](calibration/golf-schedules/a.json) | 45 → 50 | 44 → 47 | 13 → 0 |
| [B](calibration/golf-schedules/b.json) | 46 → 48 | 42 → 48 | 8 → 0 |
| [C](calibration/golf-schedules/c.json) | 50 → 50 | 45 → 49 | 7 → 0 |
| Total | 141 → 148 | 131 → 144 | 28 → 0 |

All 131 previous silver marks remained at or above silver. Thirteen more reached silver. Two shots landed outside the fairway and four valid shots were short. Both versions qualified in all 30 five-seed groups with no integrity violation. The number of groups with a mean of at least 650 rose from 22 to 28. This is why reporting individual outcomes matters when the best attempt determines the pass.

Use the [recorded file digests](calibration/golf-schedules/manifest.json) to identify the controller, event and schedules. Run these commands in each checkout with the same schedule paths. Unset `OLYMPICS_SEED_SALT` first. Published schedules are regression inputs for future changes.

```sh
python scripts/check_robustness.py golf_drive --workers 2 --schedule-file docs/calibration/golf-schedules/a.json
python scripts/check_robustness.py golf_drive --workers 2 --schedule-file docs/calibration/golf-schedules/b.json
python scripts/check_robustness.py golf_drive --workers 2 --schedule-file docs/calibration/golf-schedules/c.json
```
