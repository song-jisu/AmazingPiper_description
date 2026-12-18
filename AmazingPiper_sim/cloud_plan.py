"""From visible points in the base frame (metres) to contact goals and a collision proxy."""

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from grasp import trial
from scene import Q0, build
from surface_plan import optimize_targets, rot

TABLE = -0.015


def normals(points, origin):
    distances, ix = cKDTree(points).query(points, k=14)
    neighbours = points[ix]
    centered = neighbours - neighbours.mean(1, keepdims=True)
    e, U = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
    n = U[:, :, 0].copy()
    n[(n * (origin - points)).sum(1) < 0] *= -1
    ok = (distances[:, -1] < 0.013) & (e[:, 1] > 1.0e-6) & (e[:, 0] < 0.08 * e[:, 1])
    return n, ok


def prepare(views, T):
    if len(views) != len(T) or not len(views):
        raise ValueError("view_count")
    points = []
    ns = []
    valid = []
    for a, tr in zip(views, T):
        a = np.asarray(a, float)
        a = a[np.isfinite(a).all(1) & (a[:, 2] > TABLE) & (a[:, 2] < 0.2)]
        if len(a) < 80:
            raise ValueError("sparse_view")
        n, ok = normals(a, np.asarray(tr)[:3, 3])
        points.append(a)
        ns.append(n)
        valid.append(ok)
    P = np.vstack(points)
    N = np.vstack(ns)
    ok = np.concatenate(valid)
    dense = cKDTree(P).query(P, k=9)[0][:, -1] < 0.008
    if dense.sum() < 150:
        raise ValueError("sparse_cloud")
    top = np.percentile(P[dense, 2], 99)
    keep = dense & (P[:, 2] < top + 0.002)
    ix = np.flatnonzero(keep)
    P, N, ok = P[keep], N[keep], ok[keep]
    if top - TABLE < 0.018:
        raise ValueError("too_low")
    # Reject separated components rather than joining multiple objects with a convex hull.
    from scipy.sparse.csgraph import connected_components

    tree = cKDTree(P)
    _, labels = connected_components(
        tree.sparse_distance_matrix(tree, 0.008, output_type="coo_matrix")
    )
    biggest = np.argmax(np.bincount(labels))
    if np.sum(labels != biggest) > 30:
        raise ValueError("multiple_components")
    take = labels == biggest
    P, N, ok, ix = P[take], N[take], ok[take], ix[take]
    z = (top + TABLE) / 2
    mid = ok & (abs(N[:, 2]) < 0.4) & (abs(P[:, 2] - z) < 0.012)
    if mid.sum() < 20:
        raise ValueError("side_visibility")
    radial = np.arctan2(*np.median(P[:, :2], axis=0)[::-1])
    angles = radial + np.arange(-89, 91) * np.pi / 180
    axes = np.c_[np.cos(angles), np.sin(angles)]
    dot = N[mid, :2] @ axes.T
    scores = np.minimum((dot > 0.97).sum(0), (dot < -0.97).sum(0))
    best = np.argmax(scores - 15 * abs(angles - radial))
    if scores[best] < 6:
        raise ValueError("opposing_normals")
    agree = abs(dot[:, best]) > 0.97
    v = (np.sign(dot[agree, best, None]) * N[mid, :2][agree]).mean(0)
    yaw = np.arctan2(v[1], v[0])
    Y = rot("z", np.degrees(yaw))
    lo, hi = np.percentile(P @ Y, [0.25, 99.75], axis=0)
    p = Y @ ((hi + lo) / 2)
    p[2] = z
    local = (P - p) @ Y * 1000
    hull = P[ConvexHull(P).vertices] - p
    # When no sample reaches the table, anchor only the collision proxy.
    # These four support points cannot be selected as contacts.
    support_gap = float(hull[:, 2].min() + p[2] - TABLE)
    if support_gap > 0.003:
        pad = min(0.004, 0.1 * min(hi[:2] - lo[:2]))
        hull = np.vstack(
            [hull, [[x * pad, y * pad, TABLE - z] for x in (-1, 1) for y in (-1, 1)]]
        )
    return {
        "support_gap": support_gap,
        "p": p,
        "yaw": yaw,
        "local": local,
        "normals": N @ Y,
        "mid": mid,
        "indices": ix,
        "hull": hull,
        "half": (hi - lo) * 500,
    }


def pick(g, spread):
    u = g["local"]
    n = g["normals"]
    mid = g["mid"]
    length = g["half"][1]
    ids = []
    for i, a in enumerate((spread, 0, -spread, 0)):
        side = 1 if i < 3 else -1
        mask = mid & (side * n[:, 0] > 0.9) & (side * u[:, 0] > 4)
        if not mask.any():
            return None
        cost = (u[:, 1] - a * length) ** 2 + u[:, 2] ** 2 + 80 * (1 - side * n[:, 0])
        ids.append(int(np.argmin(np.where(mask, cost, np.inf))))
    if min(np.diff(-u[ids[:3], 1])) < 21:
        return None
    return ids


def select_cloud(views, T, coef):

    try:
        g = prepare(views, T)
    except ValueError as e:
        return None, {"reason": str(e)}
    return select_geometry(g, coef)


def select_geometry(g, coef, variants=()):
    from grasp import plan

    p, yaw = g["p"], g["yaw"]
    w = g["half"][0]
    rows = []
    report = {
        "support_gap_mm": g["support_gap"] * 1000,
        "center_m": p.tolist(),
        "yaw_deg": float(np.degrees(yaw)),
        "width_mm": 2 * w,
        "hull_vertices_m": g["hull"].tolist(),
        "trials": rows,
    }
    if w > 60:
        return None, dict(report, reason="width")
    m = build(p[:2], obj=("mesh", g["hull"], 0.0))
    best = None

    def evaluate(path, row, mode):
        nonlocal best
        prev = Q0
        for dt, q, h in path:
            if (
                np.any(abs(q - prev) * 1.875 / dt > [5, 5, 5, 5, 5, 3])
                or np.max(abs(h)) > np.pi / 2
            ):
                row["reject"] = "limits"
                return
            prev = q
        stats, _ = trial(m, path)
        row.update(stats)
        if not stats["passed"] or (mode == "four" and stats["four_fraction"] < 0.95):
            return
        score = abs(stats["min_hold_mm"] - 60) + max(stats["finger_mean_N"])
        # Same commands for each hypothesis. Selection never uses the evaluation object.
        if variants:
            row["variants"] = {}
            for key, other in variants:
                check, _ = trial(other, path)
                ok = check["passed"] and (
                    mode != "four" or check["four_fraction"] >= 0.95
                )
                row["variants"][key] = dict(ok=ok, **check)
                score = max(
                    score, abs(check["min_hold_mm"] - 60) + max(check["finger_mean_N"])
                )
            if not all(test["ok"] for test in row["variants"].values()):
                row["reject"] = "shape_uncertainty"
                return
        row["score"] = score
        if best is None or score < best[0]:
            best = (score, len(rows) - 1, path)

    for roll, spread, preload in [
        (12, 0.75, 6),
        (23, 0.85, 5),
        (0, 0.70, 4),
        (23, 0.72, 8),
    ]:
        ids = pick(g, spread)
        if ids is None:
            continue
        targets = g["local"][ids]
        row = {
            "mode": "four",
            "source_indices": g["indices"][ids].tolist(),
            "normals": g["normals"][ids].tolist(),
            "roll": roll,
            "preload": preload,
        }
        rows.append(row)
        try:
            path, info = optimize_targets(
                m, p, targets, coef, yaw, preload, roll, w, (p[2] - TABLE) * 1000
            )
        except ValueError as e:
            if str(e) != "raised IK":
                raise
            row["reject"] = str(e)
            continue
        row.update(info)
        evaluate(path, row, "four")
    if best is None:
        ids = []
        for side in (1, -1):
            mask = (
                g["mid"]
                & (side * g["normals"][:, 0] > 0.94)
                & (side * g["local"][:, 0] > 4)
            )
            if not mask.any():
                return None, dict(report, reason="missing_opposing_side")
            ids.append(
                np.argmin(
                    np.where(mask, np.linalg.norm(g["local"][:, 1:], axis=1), np.inf)
                )
            )
        targets = g["local"][ids]
        center = p + rot("z", np.degrees(yaw)) @ targets.mean(0) / 1000
        candidates = [(x, 18) for x in (0.070, 0.077, 0.083)]
        if variants:
            candidates.extend(
                [(0.070, 20), (0.070, 16), (0.073, 20), (0.067, 18), (0.073, 16)]
            )
        for k, (x, close) in enumerate(candidates):
            if k >= 3 and best is not None:
                break
            row = {
                "mode": "pinch",
                "targets_mm": targets.tolist(),
                "source_indices": g["indices"][ids].tolist(),
                "normals": g["normals"][ids].tolist(),
                "offset_m": x,
                "close_deg": close,
            }
            rows.append(row)
            try:
                path = plan(
                    m,
                    center,
                    yaw,
                    27,
                    [x, 0.015, 0.179],
                    -12 if w < 45 else -24,
                    close,
                    close,
                )
            except ValueError:
                row["close_deg"] = 16
                try:
                    path = plan(
                        m,
                        center,
                        yaw,
                        27,
                        [x, 0.015, 0.179],
                        -12 if w < 45 else -24,
                        16,
                        16,
                        adaptive=row,
                    )
                except ValueError:
                    row["reject"] = "IK"
                    continue
            evaluate(path, row, "pinch")
    return best, report
