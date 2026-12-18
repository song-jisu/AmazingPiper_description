"""Use only camera A. Evaluation uses separate MuJoCo geometry."""

import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from cloud_demo import cases
from completion import cube_fit, masked_points, plan_one
from grasp import trial
from scene import build, init
from shape_vision import capture
from surface_plan import fit_shells

root = Path(__file__).parent / "results"
out = root / "single"
out.mkdir(exist_ok=True)


def mask(f):
    b, g, r = cv2.split(f["rgb"])
    return (r > 100) & (g < 115) & (b < 75) & (r.astype(float) > 1.7 * g)


def recording():
    f = np.load(root / "zero/rgbd.npz")
    T = np.array(
        json.loads((root / "real_check/105905/candidate.json").read_text())[
            "T_base_cam"
        ]
    )
    _, labels = cv2.connectedComponents(mask(f).astype("uint8"))
    assert labels[588, 806] > 0
    roi = labels == labels[588, 806]
    fit = cube_fit(f["z"], f["K"], T, roi)
    fit["accepted"] = bool(
        fit["silhouette_iou"] >= 0.8 and fit["depth_inliers_5mm"] >= 0.65
    )
    (out / "real_cube.json").write_text(json.dumps(fit, indent=2))
    print(fit)


if __name__ == "__main__":
    import sys

    recording()
    coef = fit_shells(build([0.4, 0]))
    for name in sys.argv[1:] or [
        "cube",
        "block",
        "chamfer",
        "taper",
        "sphere",
        "cylinder",
    ]:
        m = build([0.43, 0.13], obj=cases[name])
        with mj.Renderer(m, 480, 848) as renderer:
            f = capture(init(m), renderer, "A")
        T = np.load(root / "cloud" / "block_views.npz")["T"][
            0
        ]  # fixed A extrinsic from robot/table registration
        region = mask(f)
        fit = cube_fit(f["z"], f["K"], T, region) if name == "cube" else None
        P = masked_points(f["z"], f["K"], T, region)
        np.savez(out / f"{name}.npz", P=P, T=T)
        try:
            best, r = plan_one(P, T[:3, 3], coef, fit)
        except ValueError as exc:
            best = None
            r = {"reason": str(exc)}
        r.update(cube_fit=fit, selected=None, motion_allowed=False)
        if best:
            _, i, path = best
            res, _ = trial(m, path)
            res["mode_passed"] = res["passed"] and (
                r["trials"][i]["mode"] == "pinch" or res["four_fraction"] >= 0.95
            )
            r.update(
                selected=i,
                execution=res,
                commands=[
                    {"duration": t, "arm_rad": q.tolist(), "hand_rad": h.tolist()}
                    for t, q, h in path
                ],
            )
        (out / f"{name}.json").write_text(json.dumps(r, indent=2))
        print(
            name,
            fit,
            r.get("reason"),
            r["selected"],
            r.get("execution", {}).get("min_hold_mm"),
            flush=True,
        )
