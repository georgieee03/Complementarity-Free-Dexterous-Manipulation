"""
drone_position_controller.py

Reusable outer-loop x-y position control for TacDrone.

This module intentionally does not modify main_hover.py or drone_stabilizer.py.
It provides:
  - an indexed MuJoCo state reader for the multi-drone XML layout
  - an outer position controller that maps x/y references to roll/pitch refs
  - a headless smoke test for drone_index=0

The controller does not own MuJoCo model/data. Simulation wrappers are expected
to own model/data and call OuterPositionController.compute(...) per drone.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from drone_stabilizer import TacDroneStabilizer, load_gains, quat_to_euler_zyx


def wrap_angle(angle_rad: float) -> float:
    """Wrap an angle to [-pi, pi]."""
    return float((angle_rad + np.pi) % (2.0 * np.pi) - np.pi)


def get_drone_state(data, drone_index: int) -> dict:
    """
    Read one drone state from a multi-drone MuJoCo data object.

    Parameters
    ----------
    data : mujoco.MjData
        Active simulation data.
    drone_index : int
        Zero-based drone index. drone_index=0 reads body_gyro_d1/body_quat_d1.

    Returns
    -------
    dict
        State compatible with OuterPositionController.compute(...), plus the
        fields needed by TacDroneStabilizer.compute(...).
    """
    if drone_index < 0:
        raise ValueError("drone_index must be >= 0")

    qpos_base = 7 * drone_index
    qvel_base = 6 * drone_index
    sensor_suffix = drone_index + 1

    x = float(data.qpos[qpos_base + 0])
    y = float(data.qpos[qpos_base + 1])
    z = float(data.qpos[qpos_base + 2])

    vx = float(data.qvel[qvel_base + 0])
    vy = float(data.qvel[qvel_base + 1])
    vz = float(data.qvel[qvel_base + 2])

    quat = data.sensor(f"body_quat_d{sensor_suffix}").data.copy()
    roll, pitch, yaw = quat_to_euler_zyx(quat)

    gyro = data.sensor(f"body_gyro_d{sensor_suffix}").data.copy()
    p, q, r = float(gyro[0]), float(gyro[1]), float(gyro[2])

    return {
        "x": x,
        "y": y,
        "z": z,
        "vx": vx,
        "vy": vy,
        "vz": vz,
        "roll": float(roll),
        "pitch": float(pitch),
        "yaw": float(yaw),
        "p": p,
        "q": q,
        "r": r,
    }


@dataclass
class PositionControllerConfig:
    # Body-frame position proportional gains.
    x_kp: float = 0.20
    y_kp: float = 0.20

    # Optional integral gains. Disabled by default to match Vedang's PD baseline.
    x_ki: float = 0.02
    y_ki: float = 0.02
    use_integral: bool = False
    integral_limit: float = 0.3

    # Optional derivative-on-error gains.
    x_kd: float = 0.0
    y_kd: float = 0.0

    # Velocity damping gains from qvel-derived vx/vy in the body frame.
    x_velocity_kd: float = 0.35
    y_velocity_kd: float = 0.35

    max_tilt_deg: float = 10.0


class OuterPositionController:
    """
    Yaw-aware x-y outer-loop controller.

    The controller consumes a state dict with x, y, vx, vy, and yaw. It rotates
    world-frame position error and velocity into the drone body frame, computes
    body-frame commands, and maps them to roll/pitch references for the inner
    TacDroneStabilizer.
    """

    def __init__(
        self,
        dt: float,
        config: PositionControllerConfig | None = None,
    ):
        self.dt = float(dt)
        self.config = config or PositionControllerConfig()
        self.max_tilt_rad = float(np.deg2rad(self.config.max_tilt_deg))
        self.reset()

    def reset(self):
        self._x_integral = 0.0
        self._y_integral = 0.0
        self._prev_x_error_body: float | None = None
        self._prev_y_error_body: float | None = None
        self.last_debug: dict = {}

    def compute(
        self,
        state: dict,
        x_ref: float,
        y_ref: float,
    ) -> tuple[float, float, dict]:
        """
        Compute roll_ref and pitch_ref from the current state and x/y targets.

        Parameters
        ----------
        state : dict
            Must contain x, y, vx, vy, yaw. vx/vy are optional and default to 0.
        x_ref, y_ref : float
            Desired world-frame x/y position in meters.

        Returns
        -------
        roll_ref, pitch_ref, debug_dict
            Attitude references in radians plus controller diagnostics.
        """
        x = float(state["x"])
        y = float(state["y"])
        vx_world = float(state.get("vx", 0.0))
        vy_world = float(state.get("vy", 0.0))
        yaw = float(state["yaw"])

        x_error_world = float(x_ref - x)
        y_error_world = float(y_ref - y)

        c = float(np.cos(yaw))
        s = float(np.sin(yaw))

        x_error_body = c * x_error_world + s * y_error_world
        y_error_body = -s * x_error_world + c * y_error_world

        vx_body = c * vx_world + s * vy_world
        vy_body = -s * vx_world + c * vy_world

        x_error_rate = 0.0
        y_error_rate = 0.0
        if self.dt > 0.0 and self._prev_x_error_body is not None:
            x_error_rate = (x_error_body - self._prev_x_error_body) / self.dt
        if self.dt > 0.0 and self._prev_y_error_body is not None:
            y_error_rate = (y_error_body - self._prev_y_error_body) / self.dt

        self._prev_x_error_body = float(x_error_body)
        self._prev_y_error_body = float(y_error_body)

        x_i_term = 0.0
        y_i_term = 0.0
        if self.config.use_integral and self.dt > 0.0:
            self._x_integral += float(x_error_body) * self.dt
            self._y_integral += float(y_error_body) * self.dt
            limit = abs(float(self.config.integral_limit))
            self._x_integral = float(np.clip(self._x_integral, -limit, limit))
            self._y_integral = float(np.clip(self._y_integral, -limit, limit))
            x_i_term = self.config.x_ki * self._x_integral
            y_i_term = self.config.y_ki * self._y_integral

        x_p_term = self.config.x_kp * x_error_body
        y_p_term = self.config.y_kp * y_error_body
        x_d_term = self.config.x_kd * x_error_rate
        y_d_term = self.config.y_kd * y_error_rate
        x_v_term = -self.config.x_velocity_kd * vx_body
        y_v_term = -self.config.y_velocity_kd * vy_body

        x_cmd = x_p_term + x_i_term + x_d_term + x_v_term
        y_cmd = y_p_term + y_i_term + y_d_term + y_v_term

        pitch_ref = float(np.clip(x_cmd, -self.max_tilt_rad, self.max_tilt_rad))
        roll_ref = float(np.clip(-y_cmd, -self.max_tilt_rad, self.max_tilt_rad))

        debug = {
            "x_error_world": x_error_world,
            "y_error_world": y_error_world,
            "x_error_body": float(x_error_body),
            "y_error_body": float(y_error_body),
            "vx_body": float(vx_body),
            "vy_body": float(vy_body),
            "x_p_term": float(x_p_term),
            "y_p_term": float(y_p_term),
            "x_i_term": float(x_i_term),
            "y_i_term": float(y_i_term),
            "x_d_term": float(x_d_term),
            "y_d_term": float(y_d_term),
            "x_velocity_term": float(x_v_term),
            "y_velocity_term": float(y_v_term),
            "x_cmd": float(x_cmd),
            "y_cmd": float(y_cmd),
            "roll_ref": roll_ref,
            "pitch_ref": pitch_ref,
        }
        self.last_debug = debug
        return roll_ref, pitch_ref, debug


def _find_three_drone_xml() -> str:
    here = Path(__file__).resolve().parent
    candidates = [
        here / "tacdrone_3drones.xml",
        here / "tacdrone-position-env" / "tacdrone_3drones.xml",
    ]

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    raise FileNotFoundError(
        "Could not find tacdrone_3drones.xml next to this file or in "
        "D:/IRIS_Lab/tacdrone-position-env."
    )


def _state_with_refs(
    state: dict,
    refs: tuple[float, float, float, float],
    roll_ref: float,
    pitch_ref: float,
    motors: np.ndarray,
    debug: dict,
    t: float,
) -> dict:
    x_ref, y_ref, z_ref, yaw_ref = refs
    out = dict(state)
    out.update(
        {
            "t": float(t),
            "x_ref": float(x_ref),
            "y_ref": float(y_ref),
            "z_ref": float(z_ref),
            "yaw_ref": float(yaw_ref),
            "x_error": float(x_ref - state["x"]),
            "y_error": float(y_ref - state["y"]),
            "z_error": float(z_ref - state["z"]),
            "yaw_error": wrap_angle(float(yaw_ref - state["yaw"])),
            "roll_ref": float(roll_ref),
            "pitch_ref": float(pitch_ref),
            "m1": float(motors[0]),
            "m2": float(motors[1]),
            "m3": float(motors[2]),
            "m4": float(motors[3]),
        }
    )
    out.update(debug)
    return out


def run_position_test(
    x_ref: float = 1.0,
    y_ref: float = 0.5,
    z_ref: float = 1.0,
    yaw_ref: float = 0.0,
    duration: float = 10.0,
) -> tuple[bool, list[dict]]:
    """
    Headless smoke test using drone_index=0 in the three-drone XML.

    The other drones are moved far away and left unactuated so this remains a
    focused one-drone position-controller regression test.
    """
    model = mujoco.MjModel.from_xml_path(_find_three_drone_xml())
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)

    mujoco.mj_resetData(model, data)
    initial_positions = [
        [0.0, 0.0, 0.135],
        [5.0, 0.0, 0.135],
        [0.0, 5.0, 0.135],
    ]
    for drone_index, pos in enumerate(initial_positions):
        qpos_base = 7 * drone_index
        data.qpos[qpos_base: qpos_base + 3] = pos
        data.qpos[qpos_base + 3: qpos_base + 7] = [1.0, 0.0, 0.0, 0.0]

    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)

    position_controller = OuterPositionController(dt=dt)
    stabilizer = TacDroneStabilizer(dt=dt, gains=load_gains())
    position_controller.reset()
    stabilizer.reset()

    n_steps = int(duration / dt)
    log: list[dict] = []
    last_motors = np.zeros(4, dtype=float)

    for step in range(n_steps):
        state = get_drone_state(data, drone_index=0)
        roll_ref, pitch_ref, debug = position_controller.compute(
            state=state,
            x_ref=x_ref,
            y_ref=y_ref,
        )

        motors = stabilizer.compute(
            z_sp=z_ref,
            roll_sp=roll_ref,
            pitch_sp=pitch_ref,
            yaw_sp=yaw_ref,
            z_meas=state["z"],
            roll=state["roll"],
            pitch=state["pitch"],
            yaw=state["yaw"],
            p=state["p"],
            q=state["q"],
            r=state["r"],
        )

        data.ctrl[:] = 0.0
        data.ctrl[0:4] = motors
        mujoco.mj_step(model, data)

        next_state = get_drone_state(data, drone_index=0)
        logged = _state_with_refs(
            state=next_state,
            refs=(x_ref, y_ref, z_ref, yaw_ref),
            roll_ref=roll_ref,
            pitch_ref=pitch_ref,
            motors=motors,
            debug=debug,
            t=(step + 1) * dt,
        )
        log.append(logged)
        last_motors = motors

        if step % max(1, int(0.5 / dt)) == 0:
            print(
                f"t={logged['t']:5.2f}s  "
                f"x={logged['x']:+.3f}  y={logged['y']:+.3f}  z={logged['z']:+.3f}  "
                f"roll={np.degrees(logged['roll']):+.2f}deg  "
                f"pitch={np.degrees(logged['pitch']):+.2f}deg  "
                f"yaw={np.degrees(logged['yaw']):+.2f}deg  "
                f"roll_ref={np.degrees(roll_ref):+.2f}deg  "
                f"pitch_ref={np.degrees(pitch_ref):+.2f}deg"
            )

    tail = log[-max(1, int(1.0 / dt)) :]
    x_err = np.array([s["x"] - x_ref for s in tail])
    y_err = np.array([s["y"] - y_ref for s in tail])
    z_err = np.array([s["z"] - z_ref for s in tail])
    yaw_err = np.array([s["yaw_error"] for s in tail])

    final = log[-1]
    pos_error = float(np.linalg.norm([final["x"] - x_ref, final["y"] - y_ref]))
    converged = (
        abs(float(x_err.mean())) < 0.10
        and abs(float(y_err.mean())) < 0.10
        and abs(float(z_err.mean())) < 0.05
        and abs(float(np.degrees(yaw_err.mean()))) < 5.0
        and pos_error < 0.15
    )

    print("\nPosition test summary:")
    print(f"  Target       : x={x_ref:.3f}, y={y_ref:.3f}, z={z_ref:.3f}, yaw={np.degrees(yaw_ref):.3f} deg")
    print(f"  Final state  : x={final['x']:.3f}, y={final['y']:.3f}, z={final['z']:.3f}, yaw={np.degrees(final['yaw']):.3f} deg")
    print(f"  Mean error   : x={x_err.mean():+.3f} m, y={y_err.mean():+.3f} m, z={z_err.mean():+.3f} m")
    print(f"  Final xy err : {pos_error:.3f} m")
    print(f"  Final motors : {last_motors[0]:.3f}, {last_motors[1]:.3f}, {last_motors[2]:.3f}, {last_motors[3]:.3f} N")
    print(f"  Converged    : {converged}")
    return converged, log


if __name__ == "__main__":
    run_position_test()
