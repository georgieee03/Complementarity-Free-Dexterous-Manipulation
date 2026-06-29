# TacDrone Position Control

This folder contains the x-y outer-loop position controller for the TacDrone
MuJoCo baseline.

## Current Interface

The refactored controller no longer owns a MuJoCo model, MuJoCo data object, or
simulation step loop. The caller owns the simulation and passes measured state
into the controller.

Use:

```python
state = get_drone_state(data, drone_index)
roll_ref, pitch_ref, debug = controller.compute(state, x_ref, y_ref)
```

`get_drone_state(data, drone_index)` extracts the indexed drone state from the
three-drone MuJoCo layout:

- `x`, `y`, `z` from `data.qpos[7 * drone_index : 7 * drone_index + 3]`.
- `vx`, `vy`, `vz` from `data.qvel[6 * drone_index : 6 * drone_index + 3]`.
- `roll`, `pitch`, `yaw` from `body_quat_d{drone_index + 1}`.
- `p`, `q`, `r` from `body_gyro_d{drone_index + 1}`.

`OuterPositionController.compute(state, x_ref, y_ref)` returns:

- `roll_ref`: roll setpoint in radians for the inner stabilizer.
- `pitch_ref`: pitch setpoint in radians for the inner stabilizer.
- `debug`: intermediate controller terms for logging and tuning.

The old sim-owning `DroneEnv` design was removed. This makes the controller
compatible with wrappers that already own MuJoCo state, including multi-drone
environments that maintain one controller instance per drone.

## Controller Details

The controller uses a yaw-aware body-frame transform before computing roll and
pitch references:

```python
x_error_body = cos(yaw) * x_error_world + sin(yaw) * y_error_world
y_error_body = -sin(yaw) * x_error_world + cos(yaw) * y_error_world
```

It also adds qvel-based velocity damping. World-frame `vx` and `vy` are rotated
into the body frame and used as damping terms alongside the optional
derivative-on-error terms.

`PositionControllerConfig` exposes separate x/y gains:

- `x_kp`, `y_kp`
- `x_ki`, `y_ki`
- `x_kd`, `y_kd`
- `x_velocity_kd`, `y_velocity_kd`

The integral term is optional and is off by default:

```python
use_integral = False
integral_limit = 0.3
```

When integral action is enabled, the accumulated body-frame integral error is
clamped to `[-integral_limit, integral_limit]` for anti-windup.

## Headless Test Result

The current smoke test is a single-drone, fixed-target, 10 second headless run:

- Target: `x=1.0`, `y=0.5`, `z=1.0`, `yaw=0`.
- No injected sensor noise.
- No motor lag model.
- Only `drone_index=0` is actively controlled.

Result from the refactored controller:

- Final xy error: `0.001307 m`, approximately `0.13 cm`.
- Pre-refactor reproduced final xy error: `0.052 m`, approximately `5.2 cm`.
- Improvement: roughly `40x` by exact values.
- Final motor thrusts settled near hover: `2.943 N` each.

This result has not yet been tested under moving waypoints, motor lag, sensor
noise, or full three-drone coordinated control.

## Vedang's Baseline Files

The position controller is a thin outer loop on top of Vedang's baseline hover
stack:

- `main_hover.py`: the original standalone hover demo. It should continue to
  work unchanged.
- `drone_stabilizer.py`: the inner-loop controller. It owns altitude,
  roll-rate, pitch-rate, yaw-rate PID control, motor mixing, and the original
  attitude/altitude sensor helper.
- `pid_controller.py`: the reusable discrete PID implementation used by the
  baseline stabilizer.
- `tacdrone.xml`: the original single-drone MuJoCo model.
- `best_gains.json`: tuned PID gains loaded by
  `drone_stabilizer.load_gains()` when available.

The new `drone_position_controller.py` does not replace those files. It adds
x-y tracking by generating roll and pitch setpoints, then delegates altitude,
attitude, yaw, and motor commands to the baseline stabilizer.
