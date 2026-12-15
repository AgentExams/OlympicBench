"""Check the isolated landing law against published bounce measurements.

Pass the *unmodified* supplementary ZIP from Biber et al., Sports Engineering
26, 2023, doi:10.1007/s12283-023-00442-4 (Online Resource 2). Neither the
benchmark nor this checker downloads data. The extracted CSV is never executed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import zipfile
from pathlib import Path

import mujoco
import numpy as np

from olympics.events.golf_drive.event import BALL_MASS, BALL_RADIUS, GolfDriveEvent
from olympics.events.golf_drive.turf import (
    TURF_FRICTION,
    TURF_TIME_S,
    apply_turf_losses,
    normal_damping,
)

SOURCE_SHA256 = "7cb5710d8673857ffa544b720aaf0eea16040d1ff9194b4652abfd02aabe421c"
SOURCE = "https://doi.org/10.1007/s12283-023-00442-4"


def read_data(source: Path) -> dict[str, np.ndarray]:
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the unchanged Online Resource 2 ZIP")
    measurements = {}
    with zipfile.ZipFile(source) as archive:
        for campaign, count in (("A", 330), ("B", 693)):
            with archive.open(f"ESM_2/data_campaign{campaign}.csv") as csv_file:
                a = np.loadtxt(csv_file, delimiter=",")
            if a.shape != (count, 6) or not np.isfinite(a).all() or (a[:, 1] >= 0).any():
                raise ValueError("Unexpected measurement rows")
            # Input and rebound velocities are in ball radii/s. Positive
            # backspin is anticlockwise in x-z, hence negative world y.
            a[:, [0, 1, 3, 4]] *= BALL_RADIUS
            measurements[campaign] = a
    return measurements


def split_grass(data: np.ndarray) -> np.ndarray:
    """Reserve the entire 4–6, 12–14, 20–22 and 28–30 m/s descent bands."""
    return np.floor(-data[:, 1] / 2).astype(int) % 4 != 2


class Bounce:
    """Replicate only the regulation sphere and its plane, at the landing clock."""

    def __init__(self, legacy: bool = False, refinement: int = 1):
        self.legacy = legacy
        if refinement < 1:
            raise ValueError("refinement must be positive")
        friction = 0.005 if legacy else TURF_FRICTION
        dt = GolfDriveEvent.landing_dt / refinement
        self.model = mujoco.MjModel.from_xml_string(
            f"""<mujoco>
            <option timestep="{dt}" integrator="implicitfast"/>
            <worldbody>
              <geom name="grass" type="plane" size="240 45 0.1"/>
              <body name="ball"><freejoint/>
                <geom name="ball" type="sphere" size="{BALL_RADIUS}" mass="{BALL_MASS}"/>
              </body>
            </worldbody>
            <contact><pair geom1="grass" geom2="ball" condim="3"
                solimp="0.92 0.97 0.002 0.5 2" friction="{friction} {friction} .001 .0001 .0001"/>
            </contact></mujoco>"""
        )
        self.data = mujoco.MjData(self.model)

    def measure(
        self, horizontal: float, vertical: float, spin: float, damping: float | None = None
    ) -> np.ndarray:
        model, data = self.model, self.data
        mujoco.mj_resetData(model, data)
        ratio = normal_damping(-vertical) if damping is None else damping
        model.pair_solref[0] = (
            (0.008, 0.88) if self.legacy and damping is None else (TURF_TIME_S, ratio)
        )
        data.qpos[2] = BALL_RADIUS - 1e-10
        data.qvel[[0, 2, 4]] = horizontal, vertical, -spin
        depth = 0.0
        qv = data.qvel
        surface = data.xfrc_applied[1]
        load = 0.0
        initial_energy = horizontal**2 + vertical**2 + 0.4 * (spin * BALL_RADIUS) ** 2
        peak_energy = initial_energy
        for idx in range(math.ceil(0.04 / model.opt.timestep)):
            if idx:
                surface[:] = 0
                if not self.legacy:
                    apply_turf_losses(model, data, 1, load)
                # Drag in the event is applied to velocity from the last
                # solver pass, not to the post-integration state.
                surface[:3] -= 0.15 * data.cvel[1, 3:]
                surface[3:] -= 5.0e-5 * data.cvel[1, :3]
            mujoco.mj_step(model, data)
            load = max(0.0, data.qfrc_constraint[2])
            peak_energy = max(
                peak_energy, qv[0] ** 2 + qv[2] ** 2 + 0.4 * (qv[4] * BALL_RADIUS) ** 2
            )
            depth = max(depth, BALL_RADIUS - data.qpos[2])
            if data.qpos[2] > BALL_RADIUS:
                return np.array(
                    [qv[0], qv[2], -qv[4], depth, data.time, peak_energy / initial_energy]
                )
        raise RuntimeError("Ball did not separate in 40 ms")


def errors(measured: np.ndarray, results: np.ndarray) -> dict:
    delta = results[:, :3] - measured[:, 3:]
    rms = np.sqrt((delta**2).mean(axis=0))
    return {
        "n": len(results),
        "horizontal_rmse_mps": float(rms[0]),
        "vertical_rmse_mps": float(rms[1]),
        "spin_rmse_rad_s": float(rms[2]),
        "peak_compression_mm": float(results[:, 3].max() * 1000),
        "max_energy_ratio": float(results[:, 5].max()),
    }


def estimate_coefficients(grass: np.ndarray) -> dict[str, float]:
    """Fit the normal response first, without extra load-dependent drag.

    Learn horizontal attenuation from the measured normal velocity change
    using v_out = v_in * exp(-coefficient * normal_impulse / mass).
    Contact duration, friction and spin loss are fixed modelling choices.
    """
    from scipy.interpolate import RegularGridInterpolator
    from scipy.optimize import least_squares

    fit = grass[split_grass(grass)]
    speed = -fit[:, 1]
    table = Bounce(legacy=True)
    ratios = np.linspace(0.15, 1.2, 85)
    descents = np.array([2, 5, 10, 15, 20, 25, 30, 34])
    normal = np.array(
        [
            [table.measure(20.0, -float(v), 0.0, damping=float(r))[1] for r in ratios]
            for v in descents
        ]
    )
    response = RegularGridInterpolator(
        (descents, ratios), normal, bounds_error=False, fill_value=None
    )

    def residual(params):
        ratio = np.clip(params[0] + params[1] * speed**2, 0.23, 0.98)
        return response(np.column_stack((speed, ratio))) - fit[:, 4]

    coeff = least_squares(residual, [0.27, 0.0005], loss="soft_l1").x
    horizontal = least_squares(
        lambda k: np.exp(-k * (speed + fit[:, 4])) * fit[:, 0] - fit[:, 3], [0.05], loss="soft_l1"
    ).x[0]
    return {
        "damping_intercept": float(coeff[0]),
        "damping_per_squared_mps": float(coeff[1]),
        "slide_loss_s_per_m": float(horizontal),
    }


def compare(source: Path, refit: bool = False) -> dict:
    experiments = read_data(source)
    report = {"source": SOURCE, "zip_sha256": SOURCE_SHA256, "mujoco": mujoco.__version__}
    if refit:
        report["fit"] = estimate_coefficients(experiments["B"])
    for name, old, refinement in (
        ("previous", True, 1),
        ("current", False, 1),
        ("finer", False, 2),
    ):
        simulator = Bounce(old, refinement)
        scores = {}
        for campaign in ("B", "A"):
            data = experiments[campaign]
            result = np.stack([simulator.measure(*sample[:3]) for sample in data])
            if campaign == "A":
                scores["artificial_transfer"] = errors(data, result)
            else:
                use = split_grass(data)
                scores["natural_fit"] = errors(data[use], result[use])
                scores["natural_reserved"] = errors(data[~use], result[~use])
        report[name] = scores
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Biber et al. Online Resource 2 (.zip)")
    parser.add_argument("--fit", action="store_true", help="Repeat the grass coefficient fit")
    args = parser.parse_args()
    print(json.dumps(compare(args.source, args.fit), allow_nan=False, indent=2))
