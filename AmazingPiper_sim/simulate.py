import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse, json
from pathlib import Path
import numpy as np
import cv2
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from hand_dynamics import step, errors
from scene import build, init, Q0
from vision import fit, transform, xyz

OUT = Path(__file__).resolve().parent / "results" / "dynamic"
OUT.mkdir(parents=True, exist_ok=True)


def observe(m, d, r, c):
    r.update_scene(d, camera=c)
    rgb = r.render()[:, :, ::-1].copy()
    r.enable_depth_rendering()
    z = r.render().astype(float)
    r.disable_depth_rendering()
    h, w = z.shape
    focal = h / 2 / np.tan(np.radians(m.camera(c).fovy[0]) / 2)
    K = np.array([[focal, 0, (w - 1) / 2], [0, focal, (h - 1) / 2], [0, 0, 1.0]])
    f = dict(rgb=rgb, z=z, K=K, q=d.qpos[:6].copy(), serial=c)
    cal, img = fit(f)
    cv2.imwrite(str(OUT / f"{c}_registration.png"), img)
    print(c, cal["support"], flush=True)
    if not cal["candidate_passed"]:
        raise RuntimeError("Registration failed")
    T = np.array(cal["T_base_cam"])
    points = transform(xyz(z, K), T)
    mask = (rgb[:, :, 2] > 130) & (rgb[:, :, 1] < 115) & (rgb[:, :, 0] < 80)
    p = points[mask]
    # Use visible top of a known 50 mm cube, aligned with the base axes.
    top = p[abs(p[:, 2] - 0.035) < 0.009]
    if len(top) < 60:
        raise ValueError("Insufficient top surface")
    center = (np.percentile(top, 1, axis=0) + np.percentile(top, 99, axis=0)) / 2
    center[2] = np.median(top[:, 2]) - 0.025
    truth = np.eye(4)
    truth[:3, 3] = d.camera(c).xpos
    truth[:3, :3] = d.camera(c).xmat.reshape(3, 3) @ np.diag([1, -1, -1])
    diff = T @ np.linalg.inv(truth)
    cal.update(
        cube_base_m=center.tolist(),
        camera_delta_mm=1000 * np.linalg.norm(diff[:3, 3]),
        rotation_deg=np.degrees(Rotation.from_matrix(diff[:3, :3]).magnitude()),
        cube_error_mm=1000 * np.linalg.norm(center - d.body("cube").xpos),
    )
    print(c, center, cal["cube_error_mm"], cal["rotation_deg"], flush=True)
    return cal


def ik(m, q, start):
    work = mj.MjData(m)

    def residual(x):
        work.qpos[:6] = x
        mj.mj_forward(m, work)
        R = work.body("piper_link6").xmat.reshape(3, 3)
        return np.r_[
            work.site("approach").xpos - start,
            0.09 * (R[:, 0] + [0, 0, 1]),
            0.002 * (x - q),
        ]

    result = least_squares(
        residual, q, bounds=(m.jnt_range[:6, 0] + 0.005, m.jnt_range[:6, 1] - 0.005)
    )
    print("goal", start, "q", np.degrees(result.x), "residual", result.fun[:6])
    if np.linalg.norm(result.fun[:3]) > 0.003:
        raise ValueError("Unreachable")
    return result.x


def motion(m, d, center):
    # Track a point in free space below the palm, 35 mm above the top surface.
    goal = center + np.array([0, 0, 0.060])
    via = ik(m, Q0, goal + [0, 0, 0.11])
    final = ik(m, via, goal)
    start = d.body("cube").xpos.copy()
    frames = []
    hits = set()
    peak = 0.0
    for i in range(round(6 / m.opt.timestep)):
        t = (i + 1) * m.opt.timestep
        a, b, s = (
            (Q0, via, (t - 0.5) / 2.6) if t <= 3.1 else (via, final, (t - 3.1) / 1.9)
        )
        s = np.clip(s, 0, 1)
        d.ctrl[:6] = a + (b - a) * s**3 * (10 - 15 * s + 6 * s * s)
        step(m, d)
        peak = max(peak, errors(m, d).max())
        for con in d.contact:
            ids = m.geom_bodyid[con.geom]
            if any(1 < idx < m.body("cube").id for idx in ids):
                hits.add(tuple(m.body(idx).name for idx in ids))
        if (i + 1) % round(0.04 / m.opt.timestep) == 0:
            mj.mj_forward(m, d)
            frames.append(np.r_[t, d.qpos, d.site("approach").xpos])
    err = d.site("approach").xpos - goal
    actual = d.site("approach").xpos - d.body("cube").xpos - [0, 0, 0.06]
    stats = dict(
        goal_m=goal.tolist(),
        final_m=d.site("approach").xpos.tolist(),
        tracking_mm=1000 * np.linalg.norm(err),
        actual_error_mm=1000 * np.linalg.norm(actual),
        cube_drift_mm=1000 * np.linalg.norm(d.body("cube").xpos - start),
        contacts=sorted(hits),
        max_loop_mm=float(peak * 1000),
        final_deg=np.degrees(d.qpos[:6]).tolist(),
    )
    print(stats)
    return np.array(frames), stats


def run():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--xy", type=float, nargs=2, default=[0.43, 0.13])
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    OUT = args.out.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    m = build(args.xy)
    d = init(m)
    with mj.Renderer(m, 480, 848) as r:
        observations = [observe(m, d, r, c) for c in "AB"]
    estimates = np.array([v["cube_base_m"] for v in observations])
    if np.linalg.norm(estimates[0] - estimates[1]) > 0.01:
        raise RuntimeError("Views disagree")
    frames, stats = motion(m, d, estimates.mean(0))
    report = dict(cameras=observations, motion=stats, xy=args.xy)
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    np.savetxt(
        OUT / "trajectory.csv",
        frames,
        delimiter=",",
        header="t_s,q1_rad,q2_rad,q3_rad,q4_rad,q5_rad,q6_rad,"
        + ",".join(f"hand_qpos_{i}" for i in range(m.nq - 13))
        + ",cube_x,cube_y,cube_z,qw,qx,qy,qz,ref_x,ref_y,ref_z",
        comments="",
    )
    if (
        stats["contacts"]
        or stats["max_loop_mm"] > 0.3
        or stats["actual_error_mm"] > 5
        or max(v["cube_error_mm"] for v in observations) > 5
    ):
        raise RuntimeError("Simulation check failed")
    if args.video:
        from movie import render

        render(m, d, frames, report, OUT)
    if args.viewer:
        from mujoco import viewer
        import time

        with viewer.launch_passive(m, d) as v:
            v.cam.lookat[:] = [0.2, 0, 0.18]
            v.cam.distance = 1.12
            v.cam.azimuth = 112
            v.cam.elevation = -22
            begin = time.monotonic()
            while v.is_running():
                idx = int((time.monotonic() - begin) * 25) % len(frames)
                with v.lock():
                    d.qpos[:] = frames[idx, 1 : 1 + m.nq]
                    mj.mj_forward(m, d)
                v.sync()
                time.sleep(0.012)


if __name__ == "__main__":
    run()
