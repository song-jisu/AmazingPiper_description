import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from hand_dynamics import errors, step
from scene import Q0, build, init


def mount_rotation(m):
    """Upper frame relative to the flange, expressed about link6 in the simulation."""

    def local(name):
        b = m.body(name)
        assert b.parentid[0] == m.body("piper_link6").id
        return Rotation.from_quat(np.roll(b.quat, -1)).as_matrix()

    return local("adapter_open_frame") @ local("adapter_piper_flange").T


def solve(m, d, pos, yaw, pitch, offset, q):
    a = np.radians(pitch)
    R = Rotation.from_euler("z", yaw).as_matrix() @ np.array(
        [[-np.sin(a), 0, np.cos(a)], [0, 1, 0], [-np.cos(a), 0, -np.sin(a)]]
    )
    # Offsets are defined in the original grasp frame, before the mount rotation.
    p = pos - R @ offset
    R = R @ mount_rotation(m).T

    def fn(x):
        d.qpos[:6] = x
        mj.mj_kinematics(m, d)
        F = d.body("piper_link6")
        return np.r_[F.xpos - p, 0.1 * (F.xmat - R.flatten())]

    r = least_squares(fn, q, bounds=m.jnt_range[:6].T)
    if np.linalg.norm(r.fun) > 0.0005:
        raise ValueError("ik")
    return r.x


def hand(a, b):
    return np.radians([a, -a, -10, 10, -10, 10, b, -b])


def plan(
    m,
    pos,
    yaw,
    pitch=27,
    offset=(0.077, 0.015, 0.179),
    opened=-12,
    close=18,
    thumb=18,
    adaptive=None,
):
    w = mj.MjData(m)

    def ik(dz, q):
        return solve(m, w, pos + [0, 0, dz], yaw, pitch, offset, q)

    seed = Q0.copy()
    seed[5] -= Rotation.from_matrix(mount_rotation(m)).as_rotvec()[2]
    q = ik(0, np.clip(seed, *m.jnt_range[:6].T))
    if adaptive is None:
        v = ik(0.085, q)
        lift = ik(0.06, q)
    else:
        # Keep the grasp pose. Search for reachable approach and lift postures.
        def raised(dz, key):
            for angle in range(pitch, 8, -2):
                try:
                    goal = solve(m, w, pos + [0, 0, dz], yaw, angle, offset, q)
                except ValueError:
                    continue
                if min(
                    m.jnt_range[5, 1] - goal[5], goal[5] - m.jnt_range[5, 0]
                ) < np.radians(0.5):
                    continue
                adaptive[key] = angle
                return goal
            raise ValueError("raised_ik")

        v = raised(0.085, "approach_pitch_deg")
        lift = raised(0.075, "lift_pitch_deg")
    return [
        (1.8, v, hand(opened, opened)),
        (1.2, q, hand(opened, opened)),
        (0.85, q, hand(close, thumb)),
        (0.3, q, hand(close, thumb)),
        (1.25, lift, hand(close, thumb)),
        (0.65, lift, hand(close, thumb)),
    ]


def aperture(m, opened, pitch):
    """Conservative separation of opposing distal mesh projections."""
    d = init(m)
    d.ctrl[6:] = hand(opened, opened)
    for _ in range(800):
        step(m, d)
    a = np.radians(pitch)
    axis = (
        d.body("piper_link6").xmat.reshape(3, 3)
        @ mount_rotation(m)
        @ [-np.sin(a), 0, np.cos(a)]
    )

    def limits(name):
        g = d.geom(name)
        mesh = m.mesh(m.geom(g.id).dataid[0])
        start = mesh.vertadr[0]
        v = m.mesh_vert[start : start + mesh.vertnum[0]]
        return (v @ g.xmat.reshape(3, 3).T + g.xpos) @ axis

    return float(limits("tip1_distal_shell").min() - limits("tip4_distal_shell").max())


def trial(m, path, record=False):
    d = init(m)
    h0 = d.body("cube").xpos[2]
    target = m.geom("target").id
    frames = []
    hits = set()
    force = np.zeros(4)
    centroid = np.zeros((4, 3))
    weights = np.zeros(4)
    peak = 0
    hold = []
    clock = 0
    for k, (duration, q, h) in enumerate(path):
        start = d.ctrl.copy()
        dest = np.r_[q, h]
        n = round(duration / m.opt.timestep)
        for j in range(n):
            u = (j + 1) / n
            d.ctrl[:] = start + (dest - start) * u**3 * (10 - 15 * u + 6 * u * u)
            step(m, d)
            clock += 1
            force[:] = 0
            for l, c in enumerate(d.contact):
                a, b = c.geom
                if a == target:
                    a, b = b, a
                if b == target:
                    if m.geom(a).name == "table":
                        if k == 5:
                            hits.add("table_support")
                        continue
                    name = m.geom(a).name
                    if name.startswith("tip"):
                        if k < 2:
                            hits.add("early_contact")
                        f = np.zeros(6)
                        mj.mj_contactForce(m, d, l, f)
                        finger = int(name[3]) - 1
                        force[finger] += f[0]
                        if k == 5 and f[0] > 0:
                            body = d.body("cube")
                            centroid[finger] += f[0] * (
                                (c.pos - body.xpos) @ body.xmat.reshape(3, 3)
                            )
                            weights[finger] += f[0]
                    else:
                        hits.add("non_finger_contact")
                else:
                    hits.add("collision")
            peak = max(peak, errors(m, d).max())
            height = (d.body("cube").xpos[2] - h0) * 1000
            if k == 5:
                hold.append((height, *force))
            if record and clock % 80 == 0:
                frames.append((d.qpos.copy(), height, force.copy(), k))
    hold = np.asarray(hold)
    if any(w.number for w in d.warning) or not np.isfinite(hold).all():
        raise RuntimeError("numerical failure")
    minimum = float(hold[:, 0].min())
    both = float(np.mean(hold[:, [1, 4]].min(1) > 0.05))
    passed = bool(minimum >= 45 and both >= 0.95 and peak < 0.0003 and not hits)
    return {
        "passed": passed,
        "final_mm": float(height),
        "min_hold_mm": minimum,
        "max_loop_mm": float(peak * 1000),
        "dual_fraction": both,
        "mean_normal_N": hold[:, [1, 4]].mean(0).tolist(),
        "finger_mean_N": hold[:, 1:].mean(0).tolist(),
        "finger_fraction": (hold[:, 1:] > 0.05).mean(0).tolist(),
        "contact_centers_object_mm": [
            (1000 * x / w).tolist() if w else None for x, w in zip(centroid, weights)
        ],
        "four_fraction": float(np.mean(hold[:, 1:].min(1) > 0.05)),
        "forbidden_contacts": sorted(hits),
        "hold_s": len(hold) * m.opt.timestep,
    }, frames


def select(p, spec):
    # Only reconstructed geometry is used in this model, never the evaluation body.
    m = build(p[:2], obj=spec)
    kind, size, theta = spec
    pitch = 27
    radial = np.arctan2(p[1], p[0])
    axes = (
        [(theta + i * np.pi / 2, 2 * size[i]) for i in range(2)]
        if kind == "box"
        else [(radial, 2 * size[0])]
    )
    candidates = []
    best = None
    score = np.inf
    gaps = {a: aperture(m, a, pitch) for a in (-12, -24)}
    for yaw, width in sorted(axes, key=lambda a: a[1]):
        yaw = radial + (yaw - radial + np.pi / 2) % np.pi - np.pi / 2
        opened = next((a for a, gap in gaps.items() if gap >= width + 0.006), None)
        base = {"yaw_deg": float(np.degrees(yaw)), "width_mm": width * 1000}
        if opened is None:
            candidates.append(dict(**base, reject="aperture"))
            continue
        for x in [0.070, 0.077, 0.083]:
            row = dict(**base, offset_mm=x * 1000, opening_deg=opened)
            candidates.append(row)
            try:
                path = plan(m, p, yaw, pitch, [x, 0.015, 0.179], opened)
            except ValueError:
                row.update(adaptive=True, close_deg=16, lift_target_mm=75)
                try:
                    path = plan(
                        m,
                        p,
                        yaw,
                        pitch,
                        [x, 0.015, 0.179],
                        opened,
                        16,
                        16,
                        adaptive=row,
                    )
                except ValueError:
                    row["reject"] = "arm_ik"
                    continue
            stats, _ = trial(m, path)
            row.update(stats)
            if not stats["passed"]:
                continue
            cost = (
                abs(stats["min_hold_mm"] - 60)
                + 0.05 * width * 1000
                + abs(np.diff(stats["mean_normal_N"])[0])
            )
            row["cost"] = float(cost)
            if cost < score:
                score = cost
                best = (len(candidates) - 1, path)
    return best, {
        "apertures_mm": {str(a): gap * 1000 for a, gap in gaps.items()},
        "candidates": candidates,
    }
