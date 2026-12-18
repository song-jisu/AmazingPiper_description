"""Single-view geometry hypotheses, metres. Mask source is independent of completion."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, cKDTree

from cloud_plan import TABLE, rot, select_geometry
from fusion import reliability


def masked_points(depth, K, T, mask):
    valid = mask.astype(bool) & np.isfinite(depth) & (depth > 0.1)
    y, x = np.where(valid)
    rays = np.c_[x, y, np.ones_like(x)] @ np.linalg.inv(K).T @ T[:3, :3].T
    return T[:3, 3] + depth[valid, None] * rays


def cube_fit(depth, K, T, mask, *, depth_weight=0.45, burst=None):
    """Fit an upright cube on the support plane from projected contour and depth rays."""
    adaptive = depth_weight == "adaptive"
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != depth.shape:
        raise ValueError("unaligned mask")
    y, x = np.where(mask)
    if x.size < 80:
        raise ValueError("insufficient mask")
    pixels = np.c_[x, y]
    D = np.c_[np.cos(np.arange(48) * np.pi / 24), np.sin(np.arange(48) * np.pi / 24)]
    observed = (pixels @ D.T).max(0) + 0.5
    C = T[:3, 3]
    rays = np.c_[pixels, np.ones(len(x))] @ np.linalg.inv(K).T @ T[:3, :3].T
    valid = (depth[y, x] > 0.1) & np.isfinite(depth[y, x])
    if valid.sum() < 80 and not adaptive and depth_weight != 0:
        raise ValueError("insufficient depth")
    sample = np.flatnonzero(valid)[:: max(1, valid.sum() // 240)]
    unit = np.array(
        [[i, j, k] for i in [-0.5, 0.5] for j in [-0.5, 0.5] for k in [0, 1]]
    )

    def prediction(v, ids):
        a, b, s, theta = v
        R = rot("z", np.degrees(theta))
        vertices = unit @ R.T * s + [a, b, TABLE]
        cam = (vertices - C) @ T[:3, :3] @ K.T
        uv = cam[:, :2] / cam[:, 2, None]
        o = (C - [a, b, TABLE + s / 2]) @ R
        dr = rays[ids] @ R
        dr = np.where(abs(dr) < 1e-10, 1e-10, dr)
        t1 = (-s / 2 - o) / dr
        t2 = (s / 2 - o) / dr
        entry = np.minimum(t1, t2).max(1)
        exit = np.maximum(t1, t2).min(1)
        return uv, entry, (entry <= exit) & (entry > 0), np.minimum(t1, t2).argmax(1)

    def loss(v):
        uv, z, _hit, _ = prediction(v, sample)
        return np.r_[
            ((uv @ D.T).max(0) - observed),
            np.clip((z - depth[y[sample], x[sample]]) / 0.006, -3, 3) * weight,
        ]

    weight = 0.0 if adaptive else depth_weight
    seed_depth = (
        np.median(depth[y[valid], x[valid]])
        if valid.any()
        else ((TABLE - C[2]) / rays.mean(0)[2])
    )
    side = np.clip(
        np.sqrt(len(x)) * seed_depth / K[0, 0] * 0.83,
        0.012,
        0.14,
    )
    ray = rays.mean(0)
    xy = (C + ray * ((TABLE + side / 2 - C[2]) / ray[2]))[:2]
    fits = [
        least_squares(
            loss,
            [*xy, side, t],
            bounds=([*(xy - 0.07), 0.008, -2], [*(xy + 0.07), 0.18, 2]),
            loss="soft_l1",
        )
        for t in [-0.55, 0, 0.55]
    ]
    v = min(fits, key=lambda r: r.cost).x
    extra = {}
    if adaptive:
        _, expected, hit, face = prediction(v, slice(None))
        w, faces = reliability(mask, valid, depth[y, x] - expected, face, hit, burst)
        support = float(w.sum() / len(w))
        fuse = support >= 0.05 and w.sum() >= 30
        initial = v.copy()
        if fuse:
            sample = np.flatnonzero(w > 0)
            # Bound aggregate depth influence independently of image resolution.
            budget = 360 * min(1.0, support / 0.15)
            weight = 0.45 * np.sqrt(w[sample] * budget / w.sum())
            v = least_squares(
                loss,
                initial,
                loss="soft_l1",
                bounds=([*(xy - 0.07), 0.008, -2], [*(xy + 0.07), 0.18, 2]),
            ).x
        extra = {
            "mode": "adaptive" if fuse else "silhouette_only",
            "faces": faces,
            "depth_support": support,
            "temporal": burst is not None,
            "delta_xy_mm": ((v[:2] - initial[:2]) * 1000).tolist(),
        }
    a, b, s, t = v
    uv, z, hits, _ = prediction(v, np.flatnonzero(valid))
    filled = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(filled, cv2.convexHull(np.rint(uv).astype(np.int32)), 1)
    iou = np.sum(filled & mask) / np.sum(filled | mask)
    err = np.abs(z - depth[y[valid], x[valid]])
    report = {
        "center_m": [a, b, TABLE + s / 2],
        "side_mm": s * 1000,
        "yaw_mod90_deg": (np.degrees(t) + 45) % 90 - 45,
        "silhouette_iou": float(iou),
        "median_depth_error_mm": float(np.median(err[hits]) * 1000)
        if hits.any()
        else None,
        "depth_inliers_5mm": float(np.mean(hits & (err < 0.005))) if len(err) else 0.0,
        **extra,
        "valid_pixels": int(valid.sum()),
        "motion_allowed": False,
    }
    return report


def round_body(P, camera, top, sphere):
    h = top - TABLE
    Q = P if sphere else P[P[:, 2] < top - 0.003]

    def residual(x):
        delta = Q - [x[0], x[1], TABLE + x[2]]
        return np.linalg.norm(delta if sphere else delta[:, :2], axis=1) - x[2]

    fit = least_squares(
        residual, np.r_[P[:, :2].mean(0), h / 2], loss="soft_l1", f_scale=0.001
    )
    x, y, r = fit.x
    if (
        not 0.008 < r < 0.08
        or np.percentile(abs(fit.fun), 95) > 0.0015
        or (sphere and abs(2 * r - h) > 0.003)
    ):
        raise ValueError("curvature_mismatch")
    if not sphere:
        cap = P[P[:, 2] > top - 0.0015, :2]
        if (
            not 0.80
            < cv2.contourArea(cv2.convexHull(cap.astype("float32"))) / (np.pi * r * r)
            < 1.15
        ):
            raise ValueError("cap_mismatch")
    p = np.array([x, y, TABLE + (r if sphere else h / 2)])
    yaw = np.arctan2(y, x)
    R = rot("z", np.degrees(yaw))
    a = np.arange(96) * 2 * np.pi / 96
    n = np.c_[np.cos(a), np.sin(a), np.zeros(len(a))]
    samples = n * r
    local = (P - p) @ R
    dist, ix = cKDTree(local).query(samples)
    observed = (dist < 0.003) & ((n * ((camera - p) @ R - samples)).sum(1) > 0)
    if not observed.any():
        raise ValueError("unsupported_curve")
    samples[observed] = local[ix[observed]]
    if sphere:
        hull = np.vstack(
            [
                r * (np.cos(b) * n + [0, 0, np.sin(b)])
                for b in np.linspace(-np.pi / 2, np.pi / 2, 19)
            ]
        )
    else:
        hull = np.vstack([r * n + [0, 0, d] for d in (-h / 2, h / 2)])
    g = {
        "p": p,
        "yaw": yaw,
        "local": samples * 1000,
        "normals": n,
        "mid": np.ones(len(n), bool),
        "indices": np.arange(len(samples)),
        "hull": hull @ R.T,
        "half": np.array([r, r, p[2] - TABLE]) * 1000,
        "support_gap": 0.0,
    }
    return g, {
        "prior": "sphere_fit" if sphere else "cylinder_fit",
        "observed": observed.tolist(),
        "samples_mm": g["local"].tolist(),
        "motion_allowed": False,
    }


def infer(points, camera, fit=None):
    P = points[
        np.isfinite(points).all(1) & (points[:, 2] > TABLE) & (points[:, 2] < 0.2)
    ]
    if len(P) < 80:
        raise ValueError("sparse")
    P = P[cKDTree(P).query(P, k=8)[0][:, -1] < 0.009]
    if len(P) < 80:
        raise ValueError("sparse")
    if fit is not None:
        if (
            fit.get("mode") == "silhouette_only"
            or fit["silhouette_iou"] < 0.8
            or fit["depth_inliers_5mm"] < 0.65
        ):
            raise ValueError("cube_inconsistent")
        p = np.array(fit["center_m"])
        h = fit["side_mm"] / 1000
        yaw = np.radians(fit["yaw_mod90_deg"])
        ring = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * h / 2
        prior = "cube"
    else:
        top = np.percentile(P[:, 2], 99)
        cap = P[P[:, 2] > top - 0.0015, :2]
        if len(cap) < max(40, len(P) * 0.16):
            return round_body(P, camera, top, True)
        side = P[P[:, 2] < top - 0.003]
        if len(side) > 50:
            try:
                return round_body(P, camera, top, False)
            except ValueError:
                pass
        outline = cap[ConvexHull(cap).vertices]
        outline = cv2.approxPolyDP(outline.astype("float32"), 0.0015, True).reshape(
            -1, 2
        )
        if len(outline) < 3:
            raise ValueError("ambiguous_outline")
        edges = np.roll(outline, -1, axis=0) - outline
        dx, dy = edges[np.linalg.norm(edges, axis=1).argmax()]
        yaw = np.arctan2(-dx, dy)
        radial = np.arctan2(*cap.mean(0)[::-1])
        yaw = radial + (yaw - radial + np.pi / 2) % np.pi - np.pi / 2
        Y = rot("z", np.degrees(yaw))[:2, :2]
        xy = outline @ Y
        center = (xy.max(0) + xy.min(0)) / 2
        ring = xy - center
        h = top - TABLE
        p = np.r_[Y @ center, TABLE + h / 2]
        prior = "vertical_extrusion"
    if h < 0.015:
        raise ValueError("low")
    R = rot("z", np.degrees(yaw))
    local = (P - p) @ R
    samples = []
    normals = []
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        v = b - a
        n = np.array([v[1], -v[0], 0]) / np.linalg.norm(v)
        if n[:2] @ (a + b) < 0:
            n = -n
        for t in np.linspace(0.01, 0.99, max(4, int(np.linalg.norm(v) * 1000))):
            samples.append(np.r_[a + t * v, 0])
            normals.append(n)
    samples = np.array(samples)
    normals = np.array(normals)
    dist, ix = cKDTree(local).query(samples)
    observed = (dist < 0.003) & ((normals * ((camera - p) @ R - samples)).sum(1) > 0)
    samples[observed] = local[ix[observed]]
    hull = np.array([[x, y, z] for x, y in ring for z in (-h / 2, h / 2)]) @ R.T
    g = {
        "p": p,
        "yaw": yaw,
        "local": samples * 1000,
        "normals": normals,
        "mid": np.ones(len(samples), bool),
        "indices": np.arange(len(samples)),
        "hull": hull,
        "half": np.r_[np.ptp(ring, axis=0), h] * 500,
        "support_gap": 0.0,
    }
    return g, {
        "prior": prior,
        "observed": observed.tolist(),
        "samples_mm": g["local"].tolist(),
        "motion_allowed": False,
    }


def plan_one(points, camera, coef, fit=None):
    g, meta = infer(points, camera, fit)
    best, r = select_geometry(g, coef)
    for row in r["trials"]:
        row["sources"] = [
            "observed" if meta["observed"][i] else "predicted"
            for i in row.pop("source_indices")
        ]
    r.update(meta)
    return best, r
