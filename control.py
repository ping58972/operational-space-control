"""Torque-control benchmarks for an original seven-axis MuJoCo arm."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from arm import HOME, LIMITS, forward, residual, solve


TORQUE_LIMIT = np.array([70, 75, 55, 50, 30, 24, 15])
CONTROLLERS = ("full", "task-only", "no-gravity", "no-velocity-bias", "no-feedforward",
               "joint-pd", "joint-pd-gravity")


class Robot:
    def __init__(self):
        model_path = Path(__file__).parent / "assets" / "portfolio_arm.xml"
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.scratch = mujoco.MjData(self.model)
        self.tool = self.model.site("tool").id
        self.dt = self.model.opt.timestep
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = HOME
        mujoco.mj_forward(self.model, self.data)

    def pose(self):
        return self.data.site_xpos[self.tool].copy(), self.data.site_xmat[self.tool].reshape(3, 3).copy()

    def jacobian(self, data):
        linear = np.empty((3, self.model.nv))
        angular = np.empty_like(linear)
        mujoco.mj_jacSite(self.model, data, linear, angular, self.tool)
        return np.vstack((linear, angular))

    def evaluate_at(self, q):
        self.scratch.qpos[:] = q
        self.scratch.qvel[:] = 0
        mujoco.mj_forward(self.model, self.scratch)
        return self.scratch

    def gravity(self):
        return self.evaluate_at(self.data.qpos).qfrc_bias.copy()

    def mass(self):
        mass = np.empty((self.model.nv, self.model.nv))
        try:
            mujoco.mj_fullM(self.model, self.data, mass)
        except TypeError:
            mujoco.mj_fullM(self.model, mass, self.data.qM)
        return mass

    def jdot_v(self):
        q, v = self.data.qpos, self.data.qvel
        eps = 1e-5
        plus = self.jacobian(self.evaluate_at(q + eps * v))
        minus = self.jacobian(self.evaluate_at(q - eps * v))
        return (plus - minus) @ v / (2 * eps)

    def step(self, commanded):
        limited = np.clip(commanded, -TORQUE_LIMIT, TORQUE_LIMIT)
        self.data.qfrc_applied[:] = limited
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        return float(np.max(np.abs(limited))), bool(np.any(np.abs(commanded) > TORQUE_LIMIT))


def operational_torque(robot, p_ref, r_ref, v_ref, a_ref, variant, kp):
    data = robot.data
    mass = robot.mass()
    j = robot.jacobian(data)
    p, rotation = robot.pose()
    e = residual(p, rotation, p_ref, r_ref)
    stiffness = np.r_[np.full(3, kp), np.full(3, kp * 0.65)]
    desired = stiffness * e + 2 * np.sqrt(stiffness) * (v_ref - j @ data.qvel)
    if variant != "no-feedforward":
        desired += a_ref
    gravity = robot.gravity()
    total_bias = data.qfrc_bias - data.qfrc_passive
    compensation = gravity if variant == "no-velocity-bias" else total_bias.copy()
    if variant == "no-gravity":
        compensation -= gravity
    mass_inverse_jt = np.linalg.solve(mass, j.T)
    task_inverse_mass = j @ mass_inverse_jt + 2e-6 * np.eye(6)
    rhs = desired + mass_inverse_jt.T @ compensation
    if variant != "no-velocity-bias":
        rhs -= robot.jdot_v()
    torque = j.T @ np.linalg.solve(task_inverse_mass, rhs)
    if variant != "task-only":
        projection = np.eye(7) - j.T @ np.linalg.solve(task_inverse_mass, mass_inverse_jt.T)
        torque += projection @ (compensation + 15 * (HOME - data.qpos) - 4 * data.qvel)
    return torque


def reference(t, start, task, hz, radius):
    if task == "hold":
        return start + [0, -radius, radius * 0.65], np.zeros(6), np.zeros(6)
    w = 2 * np.pi * hz
    c, s = np.cos(w * t), np.sin(w * t)
    return (start + radius * np.array([0, c - 1, s]),
            radius * w * np.array([0, -s, c, 0, 0, 0]),
            radius * w**2 * np.array([0, -c, -s, 0, 0, 0]))


def simulate(robot, variant, task, duration, hz, radius, kp, control_every):
    robot.reset()
    start, orientation = robot.pose()
    _, _, analytic = forward(HOME, jacobian=True)
    if not np.allclose(robot.jacobian(robot.data), analytic, atol=1e-10):
        raise RuntimeError("MuJoCo model and the analytic arm geometry disagree")
    q_target = None
    if variant.startswith("joint-pd"):
        target, *_ = reference(0, start, task, hz, radius)
        solution = solve(HOME, target, orientation, position_tol=1e-5, rotation_tol=1e-4)
        if not solution.solved:
            raise ValueError("The requested target is outside the tested static IK regime. Try a smaller radius")
        q_target = solution.q
    records = []
    for k in range(round(duration / robot.dt)):
        t = robot.data.time
        p_ref, v_ref, a_ref = reference(t, start, task, hz, radius)
        p, r = robot.pose()
        errors = residual(p, r, p_ref, orientation)
        if k % control_every == 0:
            if q_target is not None:
                torque = 70 * (q_target - robot.data.qpos) - 10 * robot.data.qvel
                if variant == "joint-pd-gravity":
                    torque += robot.gravity()
            else:
                torque = operational_torque(robot, p_ref, orientation, v_ref, a_ref, variant, kp)
        peak, saturates = robot.step(torque)
        records.append([t, *p_ref, *p, np.linalg.norm(errors[:3]), np.linalg.norm(errors[3:]),
                        peak, int(saturates), np.min(LIMITS - np.abs(robot.data.qpos))])
    return np.asarray(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["circle", "hold"], default="circle")
    parser.add_argument("--controllers", nargs="+", choices=CONTROLLERS, default=None)
    parser.add_argument("--duration", type=float, default=5)
    parser.add_argument("--frequency", type=float, default=0.9)
    parser.add_argument("--radius", type=float, default=0.048)
    parser.add_argument("--gain", type=float, default=240)
    parser.add_argument("--control-every", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("runs/control"))
    args = parser.parse_args()
    if min(args.duration, args.frequency, args.radius, args.gain, args.control_every) <= 0:
        parser.error("Use positive duration, frequency, radius, gain and control interval")
    if args.duration < 0.05:
        parser.error("Duration must be at least 0.05 s")
    variants = args.controllers or (["full", "no-feedforward", "no-gravity"] if args.task == "circle"
                                    else ["joint-pd", "joint-pd-gravity", "full"])
    if args.task != "hold" and any(v.startswith("joint-pd") for v in variants):
        parser.error("The joint-PD baseline uses a fixed target. Select --task hold")
    args.output.mkdir(parents=True, exist_ok=True)
    robot = Robot()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), layout="constrained")
    rows = []
    for name in variants:
        values = simulate(robot, name, args.task, args.duration, args.frequency, args.radius, args.gain, args.control_every)
        rows.extend((name, *r) for r in values)
        subset = values[values[:, 0] >= min(0.5, args.duration / 2)]
        print(f"{name:20} median {1000 * np.median(subset[:, 7]):7.2f} mm, "
              f"peak torque {np.max(subset[:, 9]):5.1f} Nm, saturation {100 * np.mean(subset[:, 10]):.1f}%")
        axes[0].plot(values[:, 0], values[:, 7] * 1000, label=name)
        axes[1].plot(values[:, 5], values[:, 6], label=name)
    axes[1].plot(values[:, 2], values[:, 3], "--", color="0.4", label="Reference")
    axes[0].set(xlabel="Time (s)", ylabel="Position error (mm)", title="Tool tracking")
    axes[1].set(xlabel="Tool y (m)", ylabel="Tool z (m)", title="Path in task space")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.savefig(args.output / "tracking.png", dpi=150)
    plt.close(fig)
    with (args.output / "tracking.csv").open("w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(["controller", "time_s", "ref_x_m", "ref_y_m", "ref_z_m", "x_m", "y_m", "z_m",
                      "position_error_m", "orientation_error_rad", "peak_torque_nm", "saturated", "joint_margin_rad"])
        out.writerows(rows)


if __name__ == "__main__":
    main()
