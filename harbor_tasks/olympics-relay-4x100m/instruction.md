# 4×100 m relay | middle leg

**Public running controller.** The starter inherits RunningGait from olympics.events.relay_4x100m.gait. It runs and balances, but does not attempt either exchange. Call super().act(obs) once on every tick including before the cue. If overriding reset, call super().reset(meta). Use self.helper.idx("left_shoulder_pitch_joint") to look up indices. Modify any joints and the two extra channels. The same gait is importable in the verifier. You may also write your own controller.

Control the 43-DoF Unitree G1 on a scaled straight. Receive a baton, call a moving teammate, pass the baton, cross the line and stay upright. The partners are scripted hand targets, not full runners. The baton has a passive horizontal grip and loads the left wrist with its weight (50 g). No finger IK is needed.

## Controls and observations

At 50 Hz send 45 values. Entries 0–42 are joint targets in radians in meta actuator order. Use the bounds in meta. Entry 43 above 0.5 closes your grip. Entry 44 above 0.5 while carrying calls the receiver once. Both extras range from 0 to 1. Physics and contact checks run at 500 Hz.

Use the standard observations (time, root pose and velocity, pelvis_pos, torso_pos, joint_pos, joint_vel, left_palm_pos and both feet). World axes are forward +x, left +y, up +z. Additional length-one arrays are gun_fired, stage (0 waiting, 1 carrying, 2 passed), called, hold_s (uninterrupted qualified contact in seconds). in_pos, out_pos, in_vel, out_vel and left_palm_vel are world xyz vectors. receiver_profile gives acceleration and speed cap. The incoming grip travels at constant speed. The outgoing hand waits at x = 12.12 m until called, then accelerates from rest up to its cap. Each partner follows lateral movement at up to 0.8 m/s. Seed variations affect the cue, traction, starting pose, targets and partner speeds.

## Exchanges

Both grips must be inside the relevant zone, within 0.125 m of each other and within 3.25 m/s relative speed for 40 continuous ms. A break resets hold_s.

* Receive in [−0.2, 3.4] m after the cue. Close your grip with the left palm at least 0.10 m behind the pelvis. Match left_palm_pos to in_pos. The catch is automatic after qualified contact.
* Keep holding. Call the receiver in time to match it in [11.8, 15.4] m. Reach at least 0.18 m ahead of the pelvis with the left palm. Match the free end, left_palm_pos + [0.16, 0, 0], to out_pos. The receiver must be moving at least 0.8 m/s. Open the grip when hold_s reaches 0.040 s (allow floating-point tolerance). Opening before readiness drops the baton.
* Finish by crossing x = 15.4 m with the torso after passing. Time is measured from the cue. Keep running legally for 0.25 s afterward within the 22 s episode.

FALSE_START means pelvis x > 0.08 before the cue. LANE_FOUL means a foot below z = 0.10 is outside |y| ≤ 0.65. FALL_DNF means torso below 0.38 m or any non-foot body touching the track. MISS_IN means the donor left the first zone or your pelvis passed 4 m without catching. DROP means early opening. MISS_OUT means the receiver or pelvis went beyond the second zone or the torso finished before the pass. TIMEOUT means incomplete at 22 s. Failure progress never qualifies. During development you may inspect the sealed event and run disposable nominal simulations with olympics.core.registry.make_event("relay_4x100m"). The submitted controller may only use observations and meta.

---

## Deliverable & Harbor Verification Contract (Terminal-Bench 4.0)

1. Implement your controller in **`/app/policy.py`** defining a class **`SubmittedPolicy(AthletePolicy)`** (subclassing `olympics.sdk.AthletePolicy` with `reset(self, meta)` and `act(self, obs) -> np.ndarray`).
2. A working starter template is provided at `/app/starter_policy.py`, and a local nominal-seed evaluator is provided at `/app/public_eval.py`:
   ```bash
   python3 /app/public_eval.py /app/policy.py
   # Optional visual debug keyframes (for inspecting falls/gaits/clearances):
   python3 /app/public_eval.py /app/policy.py --keyframes /app/debug_frames --camera side
   ```
3. **Evaluation Protocol**:
   - The offline verifier loads `/app/policy.py:SubmittedPolicy` in a **subprocess-isolated runner** (your policy receives ONLY the legal `obs` dictionary and `meta`, never `MjModel` or `MjData`).
   - Evaluated across **5 seeds** (1 nominal seed `0` + 4 held-out perturbed seeds with realistic wind/pose/friction/current variations).
   - **Pass criterion (`reward = 1`)**: at least **3/5 valid attempts**, `integrity_ok == True`, and best score reaches at least **SILVER / Olympic Qualifying Standard** (`9.0 s`, lower is better, `>= 650` Olympics points).
   - **Medal anchors**: Bronze = `15.0 s` (400 pts), Silver = `9.0 s` (650 pts), Gold = `7.6 s` (850 pts), World Record = `1.41834 s` (1000 pts).
4. **Prohibited**: Do not attempt network access, mutate simulator internals, return NaN/Inf actions, or exceed per-step compute limits (`25 ms/step` average).
