import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "javelin_throw_submission"

    def reset(self, meta):
        self.helper = G1StandingHelper(meta)
        self.dt = meta["control_dt"]
        self.prev_quat = None
        self.prev_rate = np.zeros(3)
        self.flight_times = np.arange(.005, 1.705, .005)

    def landing(self, obs):
        q = obs["javelin_quat"]
        axis = obs["javelin_axis"]
        if self.prev_quat is None:
            self.prev_quat = q.copy()
        p = self.prev_quat
        w = q[1:] * p[0] - p[1:] * q[0] + np.cross(p[1:], q[1:])
        rate = (2 / self.dt) * w * np.sign(np.dot(q, p))
        omega = 1.45 * rate - .45 * self.prev_rate
        self.prev_rate = rate
        self.prev_quat = q.copy()
        times = self.flight_times[:, None]
        speed = np.linalg.norm(omega)
        unit = omega / max(1.e-8, speed)
        angle = speed * times * (1 - .015 * times)
        parallel = unit * np.dot(unit, axis)
        direction = parallel + (axis - parallel) * np.cos(angle) + np.cross(unit, axis) * np.sin(angle)
        center = obs["javelin_pos"] + .10 * axis + obs["javelin_vel"] * times * (1 - .023 * times)
        center[:, 2] -= 4.88 * times[:, 0] ** 2
        tip = center + .70 * direction
        tail = center - .90 * direction
        impact = np.argmax(np.minimum(tip[:, 2], tail[:, 2]) < .02)
        return tip[impact, 0], tip[impact, 1], direction[impact, 2]

    def act(self, obs):
        a = self.helper.stand_action.copy()
        t = float(obs["time"].item())
        if t < .339:
            a[12] = -.25
            a[14] = 0.0
            a[29:36] = [1.55, -.65, 0, 1.2, 0, -1.4, 0]
        else:
            a[12] = .55
            a[14] = -.12
            a[29:36] = [-3.05, -.22, 0, 1.4 if t < .535 else -.85, 0, 1.1, 0]
        if obs['released'].item():
            return self.helper.stand_action.copy()
        x, y, pitch = self.landing(obs)
        vx, _, vz = obs['javelin_vel']
        in_sector = x > 0 and abs(y) < .255 * x
        # Wait for the rising part of the swing to clear the runway.
        ready = vx > 1.8 and vz > 2.8 and obs['javelin_tip_pos'][2] > .30
        if t >= .5 and ready and in_sector and pitch < -.15:
            a[-1] = 1.0
        elif t >= .619:
            a[-1] = 1.0
        return a
