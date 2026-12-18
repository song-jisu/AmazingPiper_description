"""Offline comparison. The simulator body position is used only for scoring."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np

from completion import cube_fit, infer, masked_points
from fusion import aligned_depth
from sam_mask import Segmenter
from scene import build, init
from shape_vision import capture

root = Path(__file__).parent / "results"
methods = {"contour": 0.0, "fixed": 0.45, "adaptive": "adaptive"}


def compare(z, K, T, mask, burst=None):
    return {
        k: cube_fit(z, K, T, mask, depth_weight=w, burst=burst)
        for k, w in methods.items()
    }


def recordings():
    audit = root / "depth_audit"
    cal = json.loads((root / "real_check/105905/candidate.json").read_text())
    T = np.array(cal["T_base_cam"])
    rows = {}
    for name in ["earlier", "saved", "1280", "848"]:
        if name == "saved":
            f = np.load(root / "zero/rgbd.npz")
            mask = np.load(root / "sam/recording.npz")["mask"]
        else:
            f = np.load(audit / f"{name}.npz")
            mask = np.load(audit / f"{name}_masks.npz")["orange"]
        assert str(f["serial"]) == cal["serial"] and np.allclose(f["K"], cal["K"])
        z, burst = aligned_depth(f)
        rows[name] = compare(z, f["K"], T, mask, burst)
        fit = rows[name]["adaptive"]
        try:
            infer(masked_points(z, f["K"], T, mask), T[:3, 3], fit)
        except ValueError as exc:
            rows[name]["rejection"] = str(exc)
        assert "rejection" in rows[name] and not fit["motion_allowed"]
        print(name, fit["mode"], fit["depth_support"], np.array(fit["center_m"]) * 1000)
    return rows


def simulation():
    rng = np.random.default_rng(1729)
    sam = Segmenter()
    T = np.load(root / "cloud/block_views.npz")["T"][0]
    rows = []
    for x, y, side, yaw in [
        (0.43, 0.13, 50, 0),
        (0.35, 0.08, 30, 25),
        (0.40, 0.16, 40, -34),
        (0.46, 0.05, 35, 12),
        (0.37, 0.12, 45, -15),
        (0.42, 0.09, 30, 41),
        (0.39, 0.06, 36, -22),
        (0.45, 0.11, 42, 33),
        (0.36, 0.15, 32, 6),
        (0.41, 0.04, 48, -42),
        (0.38, 0.10, 38, 17),
        (0.44, 0.14, 34, -9),
    ]:
        model = build([x, y], obj=("box", [side / 2000] * 3, np.radians(yaw)))
        d = init(model)
        with mj.Renderer(model, 480, 848) as r:
            f = capture(d, r, "A")
        b, g, red = f["rgb"].astype(float).transpose(2, 0, 1)
        # Generate the single foreground click from colour only.
        yy, xx = np.where((red > 100) & (g < 115) & (b < 75) & (red > 1.7 * g))
        mask, info = sam.predict(f["rgb"], (np.median(xx), np.median(yy)))
        z = f["z"]
        noisy = z + rng.normal(0, 0.002, z.shape)
        sparse = np.where(rng.random(z.shape) < 0.60, 0, noisy)
        empty = cube_fit(z * 0, f["K"], T, mask, depth_weight="adaptive")
        assert empty["mode"] == "silhouette_only" and empty["valid_pixels"] == 0
        for condition, measured in [
            ("clean", z),
            ("noise", noisy),
            ("missing60", sparse),
            ("bias_minus10", noisy - 0.010),
            ("bias_plus10", noisy + 0.010),
        ]:
            fits = compare(measured, f["K"], T, mask)
            truth = d.body("cube").xpos
            errors = {
                k: float(np.linalg.norm(truth - v["center_m"]) * 1000)
                for k, v in fits.items()
            }
            rows.append(
                {
                    "condition": condition,
                    "truth_m": truth.tolist(),
                    "side_mm": side,
                    "yaw_deg": yaw,
                    "sam": info,
                    "fits": fits,
                    "error_mm": errors,
                }
            )
    return rows


if __name__ == "__main__":
    real = recordings()
    sim = simulation()
    summary = {}
    for key in sorted({r["condition"] for r in sim}):
        group = [r for r in sim if r["condition"] == key]
        summary[key] = {
            k: float(np.mean([r["error_mm"][k] for r in group])) for k in methods
        }
        print(key, summary[key])
    out = root / "fusion"
    out.mkdir(exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(
            {
                "real": real,
                "sim": sim,
                "mean_3d_error_mm": summary,
                "motion_allowed": False,
            },
            indent=2,
            allow_nan=False,
        )
    )
