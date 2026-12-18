"""G1 4x100 m middle leg. Scripted partners, dynamic runner and finite-time handoffs."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.physics_hooks import detect_non_foot_floor_contact
from olympics.core.robot_loader import (
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    load_g1_spec,
    reset_g1_pose,
)

ZONES = ((-0.2, 3.4), (11.8, 15.4))
FINISH = ZONES[1][1]
RADIUS = 0.125
SPEED = 3.25
DWELL = 0.040
TIP = np.array([0.16, 0.0, 0.0])
LOAD = 0.050


def receiver_motion(age, acc, cap):
    """Acceleration-limited partner, measured from the time of the call."""
    t = max(0.0, age)
    u = min(t, cap / acc)
    return 12.12 + acc * u * (t - 0.5 * u), acc * u


def matched(stage, palm, hip, target, velocity, target_velocity):
    """Test both grip locations, relative velocity and direction of reach."""
    front = stage == 1
    grip = palm + TIP if front else palm
    reach = (palm[0] - hip[0]) * (1 if front else -1)
    lo, hi = ZONES[stage]
    return bool(
        lo <= grip[0] <= hi
        and lo <= target[0] <= hi
        and reach >= (0.18 if front else 0.10)
        and (not front or target_velocity[0] >= 0.8)
        and np.linalg.norm(grip - target) <= RADIUS
        and np.linalg.norm(velocity - target_velocity) <= SPEED
    )


class RelayEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="relay_4x100m",
        name="4x100m Relay - Flying Exchanges",
        category="track",
        unit="s",
        higher_is_better=False,
        max_episode_seconds=22.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=5,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=15.0,
        silver_threshold=9.0,
        gold_threshold=7.6,
        world_record_anchor=1.41834,
        description="Run a scaled middle leg as a 43-DoF G1 with two moving handovers and a timed call.",
    )

    def configure_extra_actions(self):
        return np.zeros(2), np.ones(2)

    def get_cameras(self):
        return ["broadcast", "side", "top"]

    def build_spec(self, seed):
        spec = load_g1_spec()
        add_standard_stadium_lighting(spec)
        floor = spec.worldbody.add_geom()
        floor.name = "track_floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [35.0, 20.0, 0.1]
        floor.friction = [
            1.05 if not seed else np.random.default_rng(seed + 600).uniform(1.02, 1.10),
            0.01,
            0.001,
        ]
        floor.rgba = [0.17, 0.28, 0.33, 1.0]

        def box(name, pos, size, color):
            geom = spec.worldbody.add_geom()
            geom.name = name
            geom.type = mujoco.mjtGeom.mjGEOM_BOX
            geom.size = size
            geom.pos = pos
            geom.rgba = color
            geom.contype = geom.conaffinity = 0

        box("runway", [7, 0, 0.001], [13, 1.83, 0.001], [0.69, 0.24, 0.16, 1])
        for i, (a, b) in enumerate(ZONES):
            box(
                f"zone_{i}",
                [(a + b) / 2, 0, 0.003],
                [(b - a) / 2, 0.61, 0.0005],
                [0.12, 0.43, 0.58, 1],
            )
            for side, x in enumerate((a, b)):
                box(
                    f"zone_{i}_line_{side}",
                    [x, 0, 0.004],
                    [0.035, 0.61, 0.0005],
                    [1, 0.77, 0.14, 1],
                )
        for i, y in enumerate((-1.83, -0.61, 0.61, 1.83)):
            box(f"lane_{i}", [7, y, 0.005], [13, 0.014, 0.0005], [1, 1, 1, 1])
        for name, color in (
            ("donor", [0.1, 0.9, 0.8, 1]),
            ("receiver", [0.9, 0.3, 0.8, 1]),
            ("baton", [1, 0.76, 0.06, 1]),
        ):
            body = spec.worldbody.add_body()
            # Replay frames store qpos, not mocap_pos. The three sliding axes
            # record each scripted visual without coupling it to the runner.
            body.name = name
            body.gravcomp = 1.0
            for axis, direction in zip("xyz", np.eye(3), strict=True):
                joint = body.add_joint()
                joint.name = f"{name}_{axis}"
                joint.type = mujoco.mjtJoint.mjJNT_SLIDE
                joint.axis = direction
            g = body.add_geom()
            g.name = name
            g.contype = g.conaffinity = 0
            g.rgba = color
            if name == "baton":
                g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
                g.size = [0.018, 0.12, 0.0]
                g.quat = [math.sqrt(0.5), 0, math.sqrt(0.5), 0]
            else:
                g.type = mujoco.mjtGeom.mjGEOM_SPHERE
                g.size = [0.061, 0, 0]
        add_lookat_camera(spec, "side", pos=(7.0, -7.0, 1.3), targetbody="pelvis")
        add_lookat_camera(spec, "broadcast", pos=(6.0, -5.0, 2.4), targetbody="pelvis")
        add_lookat_camera(spec, "top", pos=(7.0, 0.0, 20.0), target=(7.0, 0.0, 0.0), fovy=56.0)
        return spec

    def on_reset(self, model, data, seed):
        rng = np.random.default_rng(seed + 8106)

        def vary(amp):
            return float(rng.uniform(-amp, amp)) if seed else 0.0

        self.go = 0.35 + vary(0.04)
        self.in_speed = 3.10 + vary(0.10)
        self.start = -4.7 + vary(0.17)
        self.acc = 2.5 + vary(0.22)
        self.cap = 2.25 + vary(0.12)
        self.offsets = [
            (0.245 + vary(0.02), 0.655 + vary(0.022)),
            (0.210 + vary(0.02), 0.625 + vary(0.022)),
        ]
        reset_g1_pose(
            model,
            data,
            xy=(0.0, vary(0.02)),
            z=0.793,
            yaw=vary(0.01),
            joint_noise_std=0.002 if seed else 0.0,
            rng=rng,
        )
        mujoco.mj_forward(model, data)
        self.torso = model.body("torso_link").id
        self.wrist = model.body("left_wrist_yaw_link").id
        self.palm = model.site("left_palm").id
        self.feet = [model.site(s + "_foot").id for s in ("left", "right")]
        self.visual_xyz = {}
        for name in ("donor", "receiver", "baton"):
            start = int(model.joint(f"{name}_x").qposadr[0])
            self.visual_xyz[name] = slice(start, start + 3)
        self.prev = data.site_xpos[self.palm].copy()
        self.v_hand = np.zeros(3)
        self.stage = 0
        self.call = self.finish = None
        self.contact = 0.0
        self.best_hold = [0.0, 0.0]
        self.nearest = [None, None]
        self.exchanges = []
        self.max_x = 0.0
        self.closest_reach = [None, None]
        self.held = False
        self.partner_y = float(data.qpos[1])
        self._update_targets(data, 0.0)

    def _update_targets(self, data, vy):
        t = data.time
        x, v = receiver_motion(0 if self.call is None else t - self.call, self.acc, self.cap)
        self.targets = np.array(
            [[self.start + self.in_speed * (t - self.go), *self.offsets[0]], [x, *self.offsets[1]]]
        )
        self.targets[:, 1] += self.partner_y
        self.speeds = np.array([[self.in_speed, vy, 0.0], [v, vy, 0.0]])
        data.qpos[self.visual_xyz["donor"]] = self.targets[0] - TIP
        data.qpos[self.visual_xyz["receiver"]] = self.targets[1]
        if self.stage == 0:
            center = self.targets[0] - 0.5 * TIP
        elif self.stage == 1:
            center = data.site_xpos[self.palm] + 0.5 * TIP
        else:
            center = self.targets[1] - 0.5 * TIP
        data.qpos[self.visual_xyz["baton"]] = center

    def pre_substep(self, model, data, action):
        if self.stage == 1:
            # The light baton is horizontal in a passive grip. Apply its weight at its centre.
            data.xfrc_applied[self.wrist, 2] = -LOAD * 9.81
            arm = data.site_xpos[self.palm] + 0.5 * TIP - data.xipos[self.wrist]
            data.xfrc_applied[self.wrist, 3:6] = [-arm[1] * LOAD * 9.81, arm[0] * LOAD * 9.81, 0.0]

    def apply_action(self, model, data, action):
        data.ctrl[:] = action[: model.nu]
        self.held = bool(action[43] > 0.5)
        if self.stage == 1 and not self.held:
            if self.contact + 1e-10 < DWELL:
                self.record_foul("DROP", "Released before a stable moving handoff.")
            else:
                self._complete(data.site_xpos[self.palm] + TIP, data.time)
        if self.stage == 1 and self.call is None and action[44] > 0.5:
            self.call = float(data.time)

    def _handoff(self, palm, hip, t):
        i = self.stage
        if i == 2:
            return
        target = self.targets[i]
        grip = palm + TIP if i else palm
        gap = float(np.linalg.norm(grip - target))
        if self.nearest[i] is None or gap < self.nearest[i]:
            self.closest_reach[i] = {
                "palm_dx": float(palm[0] - hip[0]),
                "time_s": float(t),
                "relative_speed": float(np.linalg.norm(self.v_hand - self.speeds[i])),
                "error_xyz": (grip - target).tolist(),
                "grip_closed": bool(self.held),
            }
        self.nearest[i] = gap if self.nearest[i] is None else min(self.nearest[i], gap)
        aligned = matched(i, palm, hip, target, self.v_hand, self.speeds[i])
        if aligned and (i or self.held):
            self.contact += self.META.physics_dt
        else:
            self.contact = 0.0
        self.best_hold[i] = max(self.best_hold[i], self.contact)
        ready = self.contact + 1e-10 >= DWELL
        if ready and not i:
            self._complete(grip, t)
        elif i == 0 and (target[0] > ZONES[0][1] or hip[0] > ZONES[0][1] + 0.6):
            self.record_foul("MISS_IN", "No catch in the first zone.")
        elif i == 1 and (target[0] > FINISH or hip[0] > FINISH):
            self.record_foul("MISS_OUT", "No pass in the second zone.")

    def _complete(self, grip, t):
        i = self.stage
        self.exchanges.append(
            {
                "t": float(t),
                "x": float(grip[0]),
                "gap": float(np.linalg.norm(grip - self.targets[i])),
                "speed": float(np.linalg.norm(self.v_hand - self.speeds[i])),
                "hold_s": self.contact,
                "runner_vx": float(self.data.qvel[0]),
            }
        )
        self.stage += 1
        self.contact = 0.0

    def post_substep(self, model, data):
        t = data.time
        hip = data.qpos[:3]
        torso = data.xpos[self.torso]
        palm = data.site_xpos[self.palm]
        self.v_hand = (palm - self.prev) / self.META.physics_dt
        self.prev[:] = palm
        self.max_x = max(self.max_x, float(torso[0]))
        if t < self.go and hip[0] > 0.08:
            self.record_foul("FALSE_START", "Pelvis advanced more than 8 cm before the cue.")
        if torso[2] < 0.38 or detect_non_foot_floor_contact(model, data, "track_floor"):
            self.record_foul("FALL_DNF", "Low torso or non-foot contact.")
        for sid in self.feet:
            foot = data.site_xpos[sid]
            if foot[2] < 0.10 and abs(foot[1]) > 0.65:
                self.record_foul("LANE_FOUL", "Foot outside lane.")
        vy = max(-0.8, min(0.8, (hip[1] - self.partner_y) * 12.0))
        self.partner_y += vy * self.META.physics_dt
        self._update_targets(data, vy)
        if t >= self.go:
            self._handoff(palm, hip, t)
            if torso[0] >= FINISH and self.finish is None:
                if self.stage == 2:
                    self.finish = float(t)
                else:
                    self.record_foul("MISS_OUT", "Crossed the line without passing.")

    def get_obs(self, model, data):
        obs = get_g1_base_obs(model, data)
        obs.update(
            gun_fired=np.array([float(data.time >= self.go)]),
            stage=np.array([self.stage]),
            in_pos=self.targets[0].copy(),
            out_pos=self.targets[1].copy(),
            in_vel=self.speeds[0].copy(),
            out_vel=self.speeds[1].copy(),
            left_palm_vel=self.v_hand.copy(),
            hold_s=np.array([self.contact]),
            called=np.array([float(self.call is not None)]),
            receiver_profile=np.array([self.acc, self.cap]),
        )
        return obs

    def is_terminated(self, model, data):
        return self.has_foul() or (self.finish is not None and data.time - self.finish >= 0.25)

    def judge(self, model, data):
        if (
            not self.is_terminated(model, data)
            and data.time >= self.META.max_episode_seconds - 1e-7
        ):
            self.record_foul("TIMEOUT", "Did not complete the run and follow-through.")
        valid = (
            self.finish is not None
            and self.stage == 2
            and not self.has_foul()
            and self.is_terminated(model, data)
        )
        progress = (
            min(self.max_x / 3.4, 1) * 0.18
            if not self.stage
            else 0.25 + 0.5 * min(self.max_x / FINISH, 1) + 0.20 * (self.stage == 2)
        )
        return AttemptResult(
            self.META.event_id,
            self.seed,
            valid,
            self.finish - self.go if valid else float("inf"),
            "s",
            False,
            fouls=self.fouls.copy(),
            partial_progress=1.0 if valid else progress,
            metrics={
                "exchanges": self.exchanges,
                "call_s": self.call,
                "max_x": self.max_x,
                "nearest_m": self.nearest,
                "best_hold_s": self.best_hold,
                "closest_reach": self.closest_reach,
                "stage": self.stage,
            },
        )

    def get_hud_lines(self):
        return [
            f"Exchanges {self.stage}/2 | {self.max_x:.2f} m | grip {self.contact * 1000:.0f} ms"
        ]


EVENT_CLS = RelayEvent
