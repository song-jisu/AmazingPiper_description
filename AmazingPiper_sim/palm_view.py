"""Offline wrist sweep around URDF joint6, input from the latest pick registration."""

import json
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial import cKDTree, ConvexHull
from model import fk, cloud, arm_names, check, axis_matrix

root = Path(__file__).parent / "results"
out = root / "palm"
cal = json.loads((root / "pick/calibration.json").read_text())
assert cal["candidate_passed"]
q = np.array(cal["q_rad"])
T = np.array(cal["T_base_cam"])
K = np.array(cal["K"])
C = T[:3, 3]
raw = json.loads((out / "hand.json").read_text())
h = np.radians([raw["servos"][str(i)]["median_deg"] for i in range(1, 9)])
tree = fk(q)
F = tree["piper_link6"]
W = tree["ah_r_wrist_interface"]


def turn(a):
    return (
        F[:3, :3] @ axis_matrix(np.array([0.0, 0.0, 1.0]), np.radians(a)) @ F[:3, :3].T
    )


def view(a):
    r = turn(a)
    center = F[:3, 3] + r @ (W[:3, 3] + W[:3, 2] * 0.065 - F[:3, 3])
    v = C - center
    return np.degrees(np.arccos(np.clip(v @ (r @ W[:3, 0]) / np.linalg.norm(v), -1, 1)))


angles = np.linspace(0, 200, 2001)
a = float(min(angles, key=view))
goal = q.copy()
goal[5] += np.radians(a)
check(dict(zip(arm_names, goal, strict=True)))
assert np.allclose(turn(a) @ W[:3, :3], fk(goal)["ah_r_wrist_interface"][:3, :3])
report = dict(
    start_deg=np.degrees(q).tolist(),
    j6_goal_deg=np.degrees(goal[5]),
    delta_deg=a,
    view_before_deg=view(0),
    view_after_deg=view(a),
    cases={},
    motion_allowed=False,
)
canvas = np.load(out / "live.npy").copy()
for label, hand in [
    ("raw", h),
    ("example", h - np.radians([7, 5, 0, 7, 5, 7, 0, 7])),
    ("zero", np.zeros(8)),
]:
    p, ids, links, _ = cloud(q, hand)
    local = p[ids == 7] - F[:3, 3]
    local = local[ConvexHull(local).vertices]
    zmin = 1
    radius = 0
    near = 1
    arm = cKDTree(p[ids < 5])
    alluv = []
    for deg in np.linspace(0, a, 201):
        moving = local @ turn(deg).T + F[:3, 3]
        zmin = min(zmin, moving[:, 2].min())
        near = min(near, arm.query(moving)[0].min())
        cam = (moving - C) @ T[:3, :3] @ K.T
        alluv.append(cam[:, :2] / cam[:, 2, None])
    report["cases"][label] = dict(
        table_mm=(zmin + 0.015) * 1000, arm_sample_distance_mm=near * 1000
    )
    uv = cv2.convexHull(np.vstack(alluv).astype("float32")).astype("int32")
    cv2.polylines(canvas, [uv], True, (0, 210, 255), 2)
cv2.imwrite(str(out / "sweep.jpg"), canvas[100:490, 230:920])
print(report)
(out / "plan.json").write_text(json.dumps(report, indent=2))
