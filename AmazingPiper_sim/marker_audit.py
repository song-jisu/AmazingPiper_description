"""Static camera audit only. Input landmarks are in the current RGB frame."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from completion import TABLE, cube_fit
from fusion import aligned_depth
from sam_mask import Segmenter
from vision import plane, xyz


def audit(f, config, sam, path):
    K = f["K"]
    im = f["rgb"].copy()
    z, burst = aligned_depth(f)
    mask, info = sam.predict(im, config["click"])
    uv = np.array(config["pixels"], float)
    world = np.array(config["world_mm"], float) * 0.001
    points = xyz(z, K)
    R, d = plane(points[(z > 0.15) & (z < 2)])
    ray = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T @ R.T
    xy = ray[:, :2] * d / ray[:, 2, None]
    u, _, vt = np.linalg.svd((world - world.mean(0)).T @ (xy - xy.mean(0)))
    A = u @ np.diag([1, np.linalg.det(u @ vt)]) @ vt
    T = np.eye(4)
    T[:2, :3] = A @ R[:2]
    T[2, :3] = R[2]
    T[:2, 3] = world.mean(0) - A @ xy.mean(0)
    T[2, 3] = TABLE - d
    report = {
        "sam": info,
        "motion_allowed": False,
        "frame": "marker_rectangle",
        "config": config,
        "plane_distances_mm": (
            1000 * np.linalg.norm(xy - np.roll(xy, 1, axis=0), axis=1)
        ).tolist(),
        "plane_residuals_mm": ((xy @ A.T + T[:2, 3] - world) * 1000).tolist(),
    }
    transforms = {"depth_plane": T}
    obj = np.c_[world, np.full(len(world), TABLE)]
    if len(uv) == 4:
        ok, r, t = cv2.solvePnP(obj, uv, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        assert ok
        M = np.eye(4)
        M[:3, :3] = cv2.Rodrigues(r)[0].T
        M[:3, 3] = -M[:3, :3] @ t.ravel()
        assert M[2, 3] > 0
        transforms["pnp"] = M
    for key, T in transforms.items():

        def project(p, T=T):
            q = (p - T[:3, 3]) @ T[:3, :3] @ K.T
            return q[:, :2] / q[:, 2, None]

        fit = cube_fit(z, K, T, mask, depth_weight="adaptive", burst=burst)
        estimate = np.array(fit["center_m"][:2]) * 1000
        report[key] = {
            "T_marker_cam": T.tolist(),
            "fit": fit,
            "xy_mm": estimate.tolist(),
            "marker_residual_px": np.linalg.norm(project(obj) - uv, axis=1).tolist(),
        }
        if "truth_mm" in config:
            delta = estimate - np.array(config["truth_mm"])
            report[key].update(
                delta_mm=delta.tolist(), error_mm=float(np.linalg.norm(delta))
            )
    cv2.drawContours(
        im,
        cv2.findContours(
            mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0],
        -1,
        (0, 255, 0),
        1,
    )

    def dot(q, color, label):
        x, y = np.rint(q).astype(int)
        dx, dy = {"Origin": (-58, 22), "SAM": (20, 26), "Reference": (-52, -34)}.get(
            label, (9, -10)
        )
        cv2.drawMarker(im, (x, y), color, cv2.MARKER_CROSS, 14, 2)
        cv2.putText(im, label, (x + dx, y + dy), 0, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(im, label, (x + dx, y + dy), 0, 0.52, color, 1, cv2.LINE_AA)

    for i, pt in enumerate(uv):
        dot(pt, (0, 255, 255), str(i + 1))
    dot(project(np.array([[0, 0, TABLE]]))[0], (255, 255, 0), "Origin")
    if "truth_mm" in config:
        dot(
            project(np.array([[*config["truth_mm"], 0]]) * 0.001)[0],
            (255, 0, 255),
            "Reference",
        )
    dot(project(np.array([fit["center_m"]]))[0], (0, 255, 0), "SAM")
    cv2.imwrite(str(path.with_suffix(".jpg")), im)
    if "crop" in config:
        a, b, c, e = config["crop"]
        cv2.imwrite(
            str(path.with_suffix(".png")), cv2.resize(im[b:e, a:c], None, fx=2, fy=2)
        )
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["plane_distances_mm"])
    for key in transforms:
        print(
            key,
            report[key]["xy_mm"],
            report[key].get("error_mm"),
            report[key]["fit"]["mode"],
            report[key]["fit"]["side_mm"],
            report[key]["marker_residual_px"],
        )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    config = json.loads((folder / "layout.json").read_text())
    sam = Segmenter()
    for name in ["1280", "848"]:
        audit(
            np.load(folder / (name + ".npz")), config, sam, folder / (name + "_audit")
        )
