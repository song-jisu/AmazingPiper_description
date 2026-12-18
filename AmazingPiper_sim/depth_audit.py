"""Offline RGB-D audit. Compare a silhouette-only cube with measured depth."""

import json
from pathlib import Path

import cv2
import numpy as np

from completion import cube_fit, rot
from vision import plane, xyz

out = Path(__file__).parent / "results/depth_audit"
cal = json.loads((out.parent / "real_check/105905/candidate.json").read_text())
T = np.array(cal["T_base_cam"])


def compare(f, z, mask):
    fit = cube_fit(z, f["K"], T, mask, depth_weight=0.0)
    C = T[:3, 3]
    yaw = fit["yaw_mod90_deg"]
    R = rot("z", yaw)
    half = fit["side_mm"] / 2000
    y, x = np.where(mask)
    dirs = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(f["K"]).T @ T[:3, :3].T @ R
    origin = (C - fit["center_m"]) @ R
    a = (-half - origin) / dirs
    b = (half - origin) / dirs
    faces = np.minimum(a, b)
    expected = faces.max(1)
    valid = expected <= np.maximum(a, b).min(1)
    top = faces.argmax(1) == 2
    inside = cv2.erode(mask.astype("uint8"), np.ones((7, 7), np.uint8))[y, x] > 0
    stats = {}
    for label, roi in [
        ("all", valid),
        ("top", valid & top),
        ("sides", valid & ~top),
        ("inner", valid & inside),
    ]:
        good = roi & (z[y, x] > 0.1)
        err = (z[y[good], x[good]] - expected[good]) * 1000
        stats[label] = {
            "total": int(roi.sum()),
            "valid": int(good.sum()),
            "coverage": float(good.sum() / max(1, roi.sum())),
            "bias_mm": float(np.median(err)) if len(err) else None,
            "med_abs_mm": float(np.median(abs(err))) if len(err) else None,
            "within5": float((abs(err) < 5).sum() / max(len(err), 1)),
        }
    # Compare shifts only on the same interior rays, penalize missing samples.
    scores = []
    for dy in range(-8, 9):
        for dx in range(-8, 9):
            err = np.abs(z[y + dy, x + dx] - expected) * 1000
            scores.append((np.clip(err[inside & valid], 0, 20).mean(), dx, dy))
    score, dx, dy = min(scores)
    err = np.zeros(z.shape)
    err[y, x] = (z[y, x] - expected) * 1000
    return {
        "rgb_fit": fit,
        "joint_fit": cube_fit(z, f["K"], T, mask),
        "faces": stats,
        "best_shift_px": [dx, dy],
        "loss_at_zero_mm": scores[144][0],
        "best_loss_mm": score,
    }, err


def reprojection(f, frames):
    raw = f["raw"]
    y, x = np.where(raw > 0)
    ray = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(f["Kd"]).T
    p = ray * (raw[y, x] * f["scale"])[:, None] @ f["R"].T + f["t"]
    uv = p @ f["K"].T
    u, v = np.rint(uv[:, :2] / uv[:, 2, None]).astype(int).T
    ok = (u >= 0) & (u < 1280) & (v >= 0) & (v < 720)
    dep = frames[-1, v[ok], u[ok]]
    e = abs(dep.astype(float) - raw[y[ok], x[ok]]) * f["scale"] * 1000
    return {
        "samples": len(e),
        "fraction_within_1mm": float(np.mean(e < 1.01)),
        "median_abs_mm": float(np.median(e)),
    }


def native(f, fit):
    # Project the silhouette-only cube into the unaligned depth camera.
    A = np.eye(4)
    A[:3, :3] = f["R"]
    A[:3, 3] = f["t"]
    Td = T @ A
    R = rot("z", fit["yaw_mod90_deg"])
    half = fit["side_mm"] / 2000
    origin = (Td[:3, 3] - fit["center_m"]) @ R
    raw = f["raw"] * f["scale"]
    rays = xyz(np.ones_like(raw), f["Kd"]) @ Td[:3, :3].T @ R
    a = (-half - origin) / rays
    b = (half - origin) / rays
    faces = np.minimum(a, b)
    expected = faces.max(2)
    mask = expected <= np.maximum(a, b).min(2)
    ans = {}
    for key, m in [("top", faces.argmax(2) == 2), ("sides", faces.argmax(2) != 2)]:
        area = mask & m
        ok = area & (raw > 0)
        err = abs(raw[ok] - expected[ok]) * 1000
        ans[key] = {
            "total": int(area.sum()),
            "valid": int(ok.sum()),
            "med_abs_mm": float(np.median(err)) if len(err) else None,
        }
    return ans


def run():
    report = {}
    for name in ["earlier", "saved", "1280", "848"]:
        if name == "saved":
            f = np.load(out.parent / "zero/rgbd.npz")
            masks = {"orange": np.load(out.parent / "sam/recording.npz")["mask"]}
        else:
            f = np.load(out / f"{name}.npz")
            masks = np.load(out / f"{name}_masks.npz")
        assert str(f["serial"]) == cal["serial"] and np.allclose(f["K"], cal["K"])
        row = {"cubes": {}}
        if "depths" in f:
            frames = f["depths"]
            row["sdk_vs_raw"] = reprojection(f, frames)
            z = np.median(frames, 0) * f["scale"]
            row["time_delta_ms"] = float(np.median(abs(f["offset"])))
            roi = frames[:, masks["orange"]]
            row["per_frame_coverage"] = np.percentile(
                (roi > 0).mean(1), [0, 50, 100]
            ).tolist()
            stable = roi[:, (roi > 0).all(0)] * f["scale"] * 1000
            row["stable_pixel_sd_mm"] = float(np.median(stable.std(0)))
        else:
            z = f["z"]
        p = xyz(z, f["K"])
        R, d = plane(p[(z > 0.15) & (z < 2)])
        row["table_tilt_deg"] = float(
            np.degrees(np.arccos(np.clip(R[2] @ T[2, :3], -1, 1)))
        )
        table = (abs(p @ R[2] - d) < 0.004) & (z > 0)
        row["table_offset_mm"] = float(
            np.median((p @ T[2, :3] + T[2, 3] + 0.015)[table]) * 1000
        )
        for key, mask in masks.items():
            result, err = compare(f, z, mask)
            row["cubes"][key] = result
            if key == "orange" and "depths" in f:
                row["raw_cube"] = native(f, result["rgb_fit"])
            if key == "orange":
                np.savez_compressed(
                    out / f"{name}_roi.npz",
                    err=err[530:630, 756:856],
                    depth=z[530:630, 756:856],
                    mask=mask[530:630, 756:856],
                    rgb=f["rgb"][530:630, 756:856],
                )
        report[name] = row
    (out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
