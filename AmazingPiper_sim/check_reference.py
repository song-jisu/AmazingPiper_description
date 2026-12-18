"""Cross-check recorded orange cube only. No hardware or control."""

import json
from pathlib import Path
import cv2
import numpy as np
import trimesh
from scipy.optimize import least_squares
from completion import rot, TABLE
from fusion import aligned_depth
from vision import plane, xyz

root = Path(__file__).parent
out = root / "results/fusion"
audit = root / "results/depth_audit"
data = json.loads((out / "report.json").read_text())["real"]
cal = json.loads((root / "results/real_check/105905/candidate.json").read_text())
T = np.array(cal["T_base_cam"])
K = np.array(cal["K"])
side = 30.0


def fixed(mask, fit):
    pixels = np.argwhere(mask)[:, ::-1]
    phi = np.arange(48) * np.pi / 24
    dirs = np.array([np.cos(phi), np.sin(phi)])
    obs = (pixels @ dirs).max(0) + 0.5
    box = (
        np.array([[i, j, k] for i in [-0.5, 0.5] for j in [-0.5, 0.5] for k in [0, 1]])
        * side
        / 1000
    )

    def residual(v):
        points = box @ rot("z", v[2]).T + [v[0], v[1], TABLE]
        uv = (points - T[:3, 3]) @ T[:3, :3] @ K.T
        return ((uv[:, :2] / uv[:, 2, None]) @ dirs).max(0) - obs

    xy = np.array(fit["center_m"][:2])
    best = min(
        [
            least_squares(residual, [*xy, t], loss="soft_l1")
            for t in [-35, 0, 35, fit["yaw_mod90_deg"]]
        ],
        key=lambda r: r.cost,
    )
    return {
        "side_estimate_mm": fit["side_mm"],
        "error_mm": fit["side_mm"] - side,
        "fixed_xy_mm": (best.x[:2] * 1000).tolist(),
        "shift_mm": float(np.linalg.norm(best.x[:2] - xy) * 1000),
    }


rows = {}
for name, row in data.items():
    mask = (
        np.load(root / "results/sam/recording.npz")["mask"]
        if name == "saved"
        else np.load(audit / f"{name}_masks.npz")["orange"]
    )
    rows[name] = fixed(mask, row["adaptive"])

frame = np.load(audit / "1280.npz")
assert np.allclose(frame["K"], K)
# Manually read bolt feet, front lower pair, front upper pair, rear upper pair.
marks = np.array(
    [
        [425.0, 656.0],
        [511.0, 654.0],
        [793.0, 607.0],
        [824.0, 605.0],
        [795.0, 580.0],
        [826.0, 578.0],
        [786.0, 562.0],
        [814.0, 559.0],
    ]
)
mesh = trimesh.load(root / "../AmazingPiper/meshes/piper/base_link.STL")
v = mesh.vertices * 1000
bolts = []
for guess in [[-40, -35], [30, -35]]:
    rim = v[np.linalg.norm(v[:, :2] - guess, axis=1) < 3]
    bolts.append((rim.min(0) + rim.max(0)) / 2)
    assert np.isclose(rim[:, 2].max(), 4)
bolts = np.array(bolts)[:, :2]
assert np.allclose(bolts, [[-40, -35], [30, -35]], atol=0.05)
z, _ = aligned_depth(frame)
p = xyz(z, K)
R, d = plane(p[(z > 0.15) & (z < 2)])


def measure(uv, plate=15.0):
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T @ R.T
    h = np.array([plate + 4] * 2 + [0.0] * 2 + [side] * 4)
    points = rays[:, :2] * ((1000 * d + h) / rays[:, 2])[:, None]
    axis = points[1] - points[0]
    span = np.linalg.norm(axis)
    x, y = axis / span
    xy = (points[2:] - points[:2].mean(0)) @ [[x, -y], [y, x]] + bolts.mean(0)
    return np.r_[
        xy[2:].mean(0),
        np.linalg.norm(xy[2] - xy[3]),
        np.linalg.norm(xy[2] - xy[4]),
        span,
        np.linalg.norm(xy[:2] - xy[2:4], axis=1),
    ]


ref = measure(marks)
target = np.array(data["1280"]["adaptive"]["center_m"][:2]) * 1000
tests = {}
for label, ids in [("bolt", range(2)), ("cube", range(2, 8))]:
    values = []
    for i in ids:
        for step in [[1, 0], [-1, 0], [0, 1], [0, -1]]:
            uv = marks.copy()
            uv[i] += step
            values.append(np.linalg.norm(measure(uv)[:2] - ref[:2]))
    tests[label + "_single_pixel_max_xy_change_mm"] = max(values)
result = {
    "known_side_mm": side,
    "estimates": rows,
    "source": "depth_audit/1280.npz",
    "manual_pixels": marks.tolist(),
    "cad_holes_xy_mm": bolts.tolist(),
    "assumed_plate_mm": 15,
    "assumed_foot_mm": 4,
    "reference_xy_mm": ref[:2].tolist(),
    "top_edges_mm": ref[2:4].tolist(),
    "observed_bolt_spacing_mm": ref[4],
    "vertical_alignment_mm": ref[5:].tolist(),
    "fusion_xy_mm": target.tolist(),
    "xy_difference_mm": np.linalg.norm(target - ref[:2]),
    "plate_sweep_xy_mm": {
        str(t): measure(marks, plate=t)[:2].tolist() for t in [12, 15, 18]
    },
    **tests,
    "independent_xy_truth": False,
    "motion_allowed": False,
}
print(json.dumps(result, indent=2))
(out / "reference.json").write_text(json.dumps(result, indent=2))
img = frame["rgb"].copy()
for i, (x, y) in enumerate(marks.astype(int)):
    cv2.drawMarker(img, (x, y), (0, 255, 255), cv2.MARKER_CROSS, 7, 1)
cv2.imwrite(
    str(out / "reference.png"), cv2.resize(img[535:694, 390:860], None, fx=2, fy=2)
)
