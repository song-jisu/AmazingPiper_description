"""Fit upright primitives to two RGB-D views. No scene labels or object pose inputs."""

import numpy as np
import cv2
from scipy.optimize import least_squares
from vision import xyz, transform, fit


def capture(d, r, c):
    r.update_scene(d, camera=c)
    rgb = r.render()[:, :, ::-1].copy()
    r.enable_depth_rendering()
    z = r.render().astype(float)
    r.disable_depth_rendering()
    h, w = z.shape
    focal = h / 2 / np.tan(np.radians(43 / 2))
    K = np.array([[focal, 0, (w - 1) / 2], [0, focal, (h - 1) / 2], [0, 0, 1.0]])
    return dict(rgb=rgb, z=z, K=K, q=d.qpos[:6].copy(), serial=c)


def calibrate(d, r, out):
    transforms = []
    for c in "AB":
        cal, img = fit(capture(d, r, c))
        if not cal["candidate_passed"]:
            raise ValueError("registration")
        cv2.imwrite(str(out / f"{c}_registration.png"), img)
        transforms.append(cal["T_base_cam"])
    return transforms


def clouds(views, transforms):
    batch = []
    for f, T in zip(views, transforms, strict=True):
        b, g, r = cv2.split(f["rgb"])
        mask = (r > 100) & (g < 115) & (b < 75) & (r.astype(float) > 1.7 * g)
        p = transform(xyz(f["z"], f["K"])[mask], np.asarray(T))
        p = p[(p[:, 2] > -0.0149) & (p[:, 2] < 0.2)]
        if len(p) < 80:
            raise ValueError("insufficient pixels")
        batch.append(p)
    return batch


def estimate(batch):
    p = np.vstack(batch)
    top = np.percentile(p[:, 2], 99)
    h = top + 0.015
    flat = p[p[:, 2] > top - 0.0015]
    if h < 0.012:
        raise ValueError("too thin")
    if len(flat) < 0.18 * len(p):
        fit_s = least_squares(
            lambda x: np.linalg.norm(p - x[:3], axis=1) - x[3],
            np.r_[p.mean(0), h / 2],
            loss="soft_l1",
            f_scale=0.001,
        )
        if (
            np.percentile(abs(fit_s.fun), 90) > 0.0025
            or abs(fit_s.x[3] * 2 - h) > 0.004
        ):
            raise ValueError("unmatched surface")
        return fit_s.x[:3], ("sphere", [float(fit_s.x[3])], 0.0)
    xy = flat[:, :2].astype("float32")
    center, sz, deg = cv2.minAreaRect(xy)
    fill = cv2.contourArea(cv2.convexHull(xy)) / np.prod(sz)
    if fill > 0.89:
        return np.r_[center, top - h / 2], (
            "box",
            [sz[0] / 2, sz[1] / 2, h / 2],
            float(np.radians(deg)),
        )
    sides = p[p[:, 2] < top - 0.003, :2]
    if len(sides) < 40:
        raise ValueError("insufficient side surface")
    circle = least_squares(
        lambda x: np.linalg.norm(sides - x[:2], axis=1) - x[2],
        np.r_[center, min(sz) / 2],
        loss="soft_l1",
        f_scale=0.001,
    )
    if np.percentile(abs(circle.fun), 90) > 0.0025:
        raise ValueError("unmatched cross section")
    return np.r_[circle.x[:2], top - h / 2], (
        "cylinder",
        [float(circle.x[2]), h / 2],
        0.0,
    )
