"""Seven-axis serial arm geometry and damped least-squares pose IK."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


BASE = np.array([0.0, 0.0, 0.62])
HOME = np.array([-0.28, -0.52, 0.45, -1.18, 0.23, 0.72, 0.40])
LIMITS = np.array([2.9, 2.4, 2.9, 2.55, 2.9, 2.35, 2.9])
LINKS = np.array([[0, 0, 0.13], [0.29, 0, 0], [0.10, 0, 0], [0.23, 0, 0],
                  [0.09, 0, 0], [0.14, 0, 0], [0.085, 0, 0]])
AXES = (2, 1, 0, 1, 0, 1, 2)


def axis_rotation(axis, cosine, sine):
    first, second = (axis + 1) % 3, (axis + 2) % 3
    matrix = np.eye(3)
    matrix[first, first] = matrix[second, second] = cosine
    matrix[first, second] = -sine
    matrix[second, first] = sine
    return matrix


def forward(q, jacobian=False):
    """Return joints, tool rotation, and optionally the world Jacobian."""
    origins = [BASE.copy()]
    directions = []
    orientation = np.eye(3)
    for axis, link, c, s in zip(AXES, LINKS, np.cos(q), np.sin(q)):
        if jacobian:
            directions.append(orientation[:, axis])
        orientation = orientation @ axis_rotation(axis, c, s)
        origins.append(origins[-1] + orientation @ link)
    points = np.stack(origins)
    if jacobian:
        directions = np.stack(directions)
        linear = np.cross(directions, points[-1] - points[:-1])
        return points, orientation, np.vstack((linear.T, directions.T))
    return points, orientation


def residual(position, rotation, position_ref, rotation_ref):
    return np.r_[position_ref - position, Rotation.from_matrix(rotation_ref @ rotation.T).as_rotvec()]


@dataclass(frozen=True)
class IKResult:
    q: np.ndarray
    trajectory: np.ndarray
    errors: np.ndarray
    solved: bool


def solve(q0, p_ref, r_ref, jacobian_frame="world", error_frame="world", damping=0.035,
          gain=0.75, max_step=0.35, max_iter=120, position_tol=0.002, rotation_tol=0.015):
    if jacobian_frame not in ("world", "body") or error_frame not in ("world", "body"):
        raise ValueError("Use world or body coordinates")
    if min(damping, gain, max_step, max_iter, position_tol, rotation_tol) <= 0:
        raise ValueError("IK gains, limits and iteration budget must be positive")
    q = np.clip(q0, -LIMITS, LIMITS)
    path, errors = [], []
    weight = np.array([1, 1, 1, 0.45, 0.45, 0.45])
    for k in range(max_iter + 1):
        points, rotation, j = forward(q, jacobian=True)
        e = residual(points[-1], rotation, p_ref, r_ref)
        p_error, r_error = np.linalg.norm(e[:3]), np.linalg.norm(e[3:])
        path.append(q.copy())
        errors.append([p_error, r_error])
        solved = p_error <= position_tol and r_error <= rotation_tol
        if solved or k == max_iter:
            break
        if jacobian_frame == "body":
            j = np.vstack((rotation.T @ j[:3], rotation.T @ j[3:]))
        if error_frame == "body":
            e = np.r_[rotation.T @ e[:3], rotation.T @ e[3:]]
        j = weight[:, None] * j
        delta = gain * (j.T @ np.linalg.solve(j @ j.T + damping**2 * np.eye(6), weight * e))
        step_size = np.linalg.norm(delta)
        if step_size > max_step:
            delta *= max_step / step_size
        q = np.clip(q + delta, -LIMITS, LIMITS)
    return IKResult(q, np.stack(path), np.asarray(errors), solved)


def foot_clearance(q, floor=0.12):
    """Geometric floor proxy for the demo arm's link centerlines."""
    return float(forward(q)[0][:, 2].min() - floor)
