"""Offline multi-contact planning using a fitted distal-shell model and MuJoCo trials."""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from grasp import mount_rotation, solve, trial
from hand_dynamics import step
from scene import Q0, build, init


def rot(axis, deg):
    return Rotation.from_euler(axis, deg, degrees=True).as_matrix()


def basis(a, b):
    return np.stack([np.ones_like(a), a, b, a * a, a * b, b * b], axis=-1)


def fit_shells(m):
    # Regress the inner pad and lowest shell point in the grasp frame.
    d = init(m)
    inputs, points = [], []
    for a, b in [
        (0, 0),
        (10, 0),
        (20, 0),
        (0, 25),
        (0, -25),
        (18, 25),
        (18, -25),
        (-14, 0),
        (-12, 22),
        (-12, -22),
        (26, 0),
    ]:
        d.ctrl[6:] = np.radians([a + b, b - a] * 4)
        for _ in range(600):
            step(m, d)
        F = d.body("piper_link6")
        R = F.xmat.reshape(3, 3) @ mount_rotation(m)
        pads = []
        for i in range(4):
            g = d.geom(f"tip{i + 1}_distal_shell")
            mesh = m.mesh(m.geom(g.id).dataid[0])
            start = mesh.vertadr[0]
            v = m.mesh_vert[start : start + mesh.vertnum[0]]
            v = (v @ g.xmat.reshape(3, 3).T + g.xpos - F.xpos) @ R * 1000
            u = v @ rot("y", 117).T
            edge = u[:, 0] * (1 if i < 3 else -1)
            pads.append([v[edge < edge.min() + 0.8].mean(0), v[u[:, 2].argmin()]])
        inputs.append(basis(a, b))
        points.append(pads)
    return np.linalg.lstsq(inputs, np.reshape(points, (len(points), -1)), rcond=None)[
        0
    ].reshape(6, 4, 2, 3)


def predict(coef, ab):
    return np.einsum("ij,jikl->ikl", basis(ab[:4], ab[4:]), coef)


def motors(ab):
    return np.radians(np.column_stack((ab[4:] + ab[:4], ab[4:] - ab[:4])).ravel())


def contacts(spec, spread):
    kind, sz, _theta = spec
    w = sz[0] * 1000
    length = sz[1] * 1000 if kind == "box" else w
    y = np.array([spread, 0, -spread, 0]) * length
    x = np.full(4, w) if kind == "box" else np.sqrt(w * w - y * y)
    x[-1] *= -1
    return np.c_[x, y, np.zeros(4)]


def optimize(m, p, spec, coef, yaw, spread, preload, roll):
    targets = contacts(spec, spread)
    return optimize_targets(
        m, p, targets, coef, yaw, preload, roll, spec[1][0] * 1000, spec[1][-1] * 1000
    )


def optimize_targets(m, p, targets, coef, yaw, preload, roll, half_width, height):
    """Targets are ordered by finger in the grasp frame, in millimetres."""
    M = mount_rotation(m)
    Y = rot("z", np.degrees(yaw))
    d = mj.MjData(m)

    def frame(q):
        d.qpos[:6] = q
        mj.mj_kinematics(m, d)
        F = d.body("piper_link6")
        return (F.xpos - p) @ Y * 1000, Y.T @ F.xmat.reshape(3, 3) @ M

    seed = Q0.copy()
    seed[5] -= Rotation.from_matrix(M).as_rotvec()[2]
    seed = np.clip(seed, *m.jnt_range[:6].T)
    try:
        seed = solve(m, d, p, yaw, 27, [0.077, -0.011, 0.179], seed)
    except ValueError:
        pass
    opening = np.array([-13.0] * 4)
    ab0 = np.array([14, 13, 8, 15, -10, 0, 10, 22.0])
    lower, upper = m.jnt_range[:6].T

    def loss(x):
        q = x[:6]
        ab = x[6:]
        t, R = frame(q)
        pads = predict(coef, ab) @ R.T + t
        opened = predict(coef, np.r_[opening, ab[4:]]) @ R.T + t
        delta = pads[:, 0] - targets
        delta[:, 0] += np.array([1, 1, 1, -1.7]) * preload
        return np.r_[
            (delta * [2, 1, 0.75]).ravel(),
            ((R - rot("x", roll) @ rot("y", 117)) * 30).ravel(),
            (ab - ab0) * 0.14,
            np.minimum(0, opened[:, 1, 2] + height - 4) * 3,
            np.minimum(0, pads[:, 1, 2] + height - 3) * 3,
            np.minimum(0, opened[:3, 0, 0] - half_width - 7) * 2,
            min(0, -opened[3, 0, 0] - half_width - 7) * 2,
        ]

    res = least_squares(
        loss,
        np.r_[seed, ab0],
        bounds=(np.r_[lower, [-8] * 4, [-35] * 4], np.r_[upper, [32] * 4, [35] * 4]),
        max_nfev=65,
    )
    q = res.x[:6]
    ab = res.x[6:]
    t, R = frame(q)

    def raised(dz):
        def fn(s):
            a, B = frame(s)
            return np.r_[a - t - [0, 0, dz], (B - R).ravel() * 95]

        sol = least_squares(fn, q, bounds=(lower, upper))
        if np.linalg.norm(sol.fun) > 5:
            raise ValueError("raised IK")
        return sol.x

    v, lift = raised(85), raised(60)

    # Joint refinement over 18 arm coordinates and eight independent motor coordinates.
    # The vertical pose constraints couple the three arm waypoints to the pad loss.
    def combined(x):
        t0, R0 = frame(x[:6])
        residual = [loss(x[:14])]
        for s, dz in [(x[14:20], 85), (x[20:], 60)]:
            u, B = frame(s)
            residual.extend(
                [u - t0 - [0, 0, dz], (B - R0).ravel() * 95, (s - x[:6]) * 2]
            )
        return np.concatenate(residual)

    joint = least_squares(
        combined,
        np.r_[res.x, v, lift],
        max_nfev=20,
        bounds=(
            np.r_[lower, [-8] * 4, [-35] * 4, lower, lower],
            np.r_[upper, [32] * 4, [35] * 4, upper, upper],
        ),
    )
    q, ab, v, lift = np.split(joint.x, [6, 14, 20])
    t, R = frame(q)
    h = motors(ab)
    o = motors(np.r_[opening, ab[4:]])
    path = [
        (1.8, v, o),
        (1.2, q, o),
        (0.85, q, h),
        (0.3, q, h),
        (1.25, lift, h),
        (0.65, lift, h),
    ]
    return path, {
        "cost": joint.cost,
        "ab": ab.tolist(),
        "targets_mm": targets.tolist(),
        "predicted_mm": (predict(coef, ab)[:, 0] @ R.T + t).tolist(),
    }


def surface_select(p, spec, coef):
    kind, sz, theta = spec
    radial = np.arctan2(p[1], p[0])
    dims = list(sz)
    if kind == "box" and dims[0] > dims[1]:
        dims[0], dims[1] = dims[1], dims[0]
        theta += np.pi / 2
    yaw = (
        radial + (theta - radial + np.pi / 2) % np.pi - np.pi / 2
        if kind == "box"
        else radial
    )
    scene = build(p[:2], obj=spec)
    rows = []
    best = None
    if dims[0] * 2 > 0.12:
        return None, [{"reject": "width"}]
    for roll, spread, preload in [
        (12, 0.75, 6),
        (23, 0.85, 5),
        (0, 0.70, 4),
        (23, 0.72, 8),
    ]:
        row = {
            "roll_deg": roll,
            "spread": spread,
            "preload_mm": preload,
            "yaw_deg": float(np.degrees(yaw)),
        }
        rows.append(row)
        try:
            path, details = optimize(
                scene, p, (kind, dims, yaw), coef, yaw, spread, preload, roll
            )
        except ValueError as exc:
            if str(exc) != "raised IK":
                raise
            row["reject"] = str(exc)
            continue
        row.update(details)
        # Reject out-of-range actuator commands and over-speed quintic segments.
        prev = Q0
        for dt, q, h in path:
            if (
                np.any(np.abs(q - prev) * 1.875 / dt > [5, 5, 5, 5, 5, 3])
                or np.max(np.abs(h)) > np.pi / 2
            ):
                row["reject"] = "limits"
                break
            prev = q
        if "reject" in row:
            continue
        stats, _ = trial(scene, path)
        row.update(stats)
        if not stats["passed"] or stats["four_fraction"] < 0.95:
            continue
        score = (
            abs(stats["min_hold_mm"] - 60)
            + max(stats["finger_mean_N"])
            - min(stats["finger_mean_N"])
        )
        row["score"] = score
        if best is None or score < best[0]:
            best = (score, len(rows) - 1, path)
    return best, rows
