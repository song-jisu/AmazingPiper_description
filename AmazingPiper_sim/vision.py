import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from model import cloud


def xyz(z, K):
    y, x = np.indices(z.shape)
    return (
        np.stack(
            [(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(z)], -1
        )
        * z[..., None]
    )


def plane(p):
    rng = np.random.default_rng(12)
    pts = rng.choice(p, 6000)
    a, b, c = rng.choice(pts, (3, 600))
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
    off = (a * normals).sum(1)
    score = (abs(pts @ normals.T - off) < 0.006).sum(0)
    score[(np.linalg.norm(normals, axis=1) < 0.99) | (abs(off) < 0.15)] = 0
    j = score.argmax()
    if score[j] < 850:
        raise ValueError("table plane not found")
    n, d = normals[j], off[j]
    for eps in [0.009, 0.005, 0.004]:
        v = p[abs(p @ n - d) < eps]
        n = np.linalg.eigh(np.cov(v.T))[1][:, 0]
        d = np.median(v @ n)
    if d > 0:
        n, d = -n, -d
    x = np.cross([0, 1, 0], n)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(n, x), n]), d


def rz(a):
    return Rotation.from_euler("z", a).as_matrix()


def seeds(obs, m):
    # Correlate height slices in a metric grid on the table plane.
    def grid(p, size):
        g = np.zeros((size, size, 4), np.float32)
        x, y = np.rint(p[:, :2] / 0.008).astype(int).T + size // 2
        ok = (x >= 0) & (x < size) & (y >= 0) & (y < size)
        g[y[ok], x[ok], np.digitize(p[ok, 2], [0.105, 0.21, 0.33])] = 1
        return cv2.GaussianBlur(g, (5, 5), 1)

    target = grid(obs, 560)
    results = []
    for a in np.arange(72) * np.pi / 36:
        tpl = grid(m @ rz(a).T, 200)
        scores = cv2.matchTemplate(target, tpl, cv2.TM_CCORR_NORMED)
        _, s, _, loc = cv2.minMaxLoc(scores)
        results.append((s, a, *(0.008 * (np.array(loc) - 180))))
    return sorted(results, reverse=True)


def transform(p, T):
    return p @ T[:3, :3].T + T[:3, 3]


def project(p, K, shape):
    uv = p @ K.T
    x, y = np.rint(uv[:, :2] / np.maximum(uv[:, 2:], 1e-6)).astype(int).T
    idx = (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0]) & (p[:, 2] > 0)
    return idx, x[idx], y[idx]


def fit(f, table=-0.015, *, cloud_fn=cloud, prior=None):
    z, K, q = f["z"], f["K"], f["q"]
    model, ids, links, norms = cloud_fn(q, f.get("hand"))
    p = xyz(z, K)
    valid = p[(z > 0.15) & (z < 2)]
    R, d = plane(valid)
    t = np.array([0, 0, table - d])
    scene = valid @ R.T + t
    obs = scene[(scene[:, 2] > 0.024) & (scene[:, 2] < 0.85)]
    mask = (ids < 7) & (model[:, 2] > 0.024)
    m = model[mask]
    candidates = seeds(obs, m)
    tree = cKDTree(obs)

    def refine(seed):
        _, a, x, y = seed
        for j in range(18):
            src = m[::32] @ rz(a).T
            dist, ii = tree.query(src + [x, y, 0], distance_upper_bound=0.06)
            ok = dist < max(0.016, 0.055 - j * 0.002)
            if ok.sum() < 80:
                break
            u = src[ok, :2]
            v = obs[ii[ok], :2]
            u0 = u - u.mean(0)
            v0 = v - v.mean(0)
            da = np.arctan2(
                (u0[:, 0] * v0[:, 1] - u0[:, 1] * v0[:, 0]).sum(), (u0 * v0).sum()
            )
            a += da
            x, y = v.mean(0) - u.mean(0) @ rz(da)[:2, :2].T
        T = np.eye(4)
        T[:3, :3] = rz(-a) @ R
        T[:3, 3] = rz(-a) @ (t - [x, y, 0])
        return T

    def metric(T, step=5):
        cam = transform(model[::step], np.linalg.inv(T))
        inside, x, y = project(cam, K, z.shape)
        buf = np.full_like(z, 10.0)
        np.minimum.at(buf, (y, x), cam[inside, 2])
        near = cam[inside, 2] <= cv2.erode(buf, np.ones((3, 3), np.uint8))[y, x] + 0.004
        err = np.abs(z[y, x] - cam[inside, 2])
        labels = ids[::step][inside]
        support = []
        for group in ([0], [1, 2], [3, 4, 5, 6], [7]):
            sel = near & np.isin(labels, group)
            support.append(float(np.sum(sel & (err < 0.016)) / max(50, sel.sum())))
        return np.mean(support[:3]), support

    fits = []
    if prior is not None:
        fits.append((metric(prior)[0], prior.copy()))
    for seed in candidates[:10]:
        T = refine(seed)
        fits.append((metric(T)[0], T))
    fits.sort(key=lambda v: -v[0])
    T = fits[0][1]
    # Refine against measured visible surfaces, reject clutter and occlusion.
    body = model[ids < 7]
    ref = cKDTree(body)
    subset = obs[::4]
    camera = (subset - t) @ R
    for j in range(16):
        b = transform(camera, T)
        dist, ii = ref.query(b, distance_upper_bound=max(0.009, 0.022 - 0.001 * j))
        ok = np.isfinite(dist)
        if ok.sum() < 100:
            break
        u = b[ok]
        v = body[ii[ok]]
        normal = norms[ids < 7][ii[ok]]
        keep = (normal * (T[:3, 3] - u)).sum(1) > 0.12
        u, v, normal = u[keep], v[keep], normal[keep]
        if len(u) < 80:
            break
        A = np.c_[np.cross(u, normal), normal]
        residual = ((v - u) * normal).sum(1)
        table_cam = (R.T @ np.array([[0, 0.25, -0.25], [0, 0.25, 0.25], [d, d, d]])).T
        ground = transform(table_cam, T)
        up = np.tile([0.0, 0.0, 1.0], (3, 1))
        W = np.sqrt(len(u) / 10)
        A = np.vstack([A, W * np.c_[np.cross(ground, up), up]])
        residual = np.r_[residual, W * (table - ground[:, 2])]
        step = np.linalg.lstsq(A, residual, rcond=None)[0]
        rot = Rotation.from_rotvec(step[:3]).as_matrix()
        T[:3, :3] = rot @ T[:3, :3]
        T[:3, 3] = rot @ T[:3, 3] + step[3:]
        if np.linalg.norm(step) < 1e-5:
            break
    # Align visible surfaces using robust depth error in image space.
    sample = body[::4] if metric(T)[1][3] < 0.40 else model[::4]

    def loss(P):
        idx, x, y = project((sample - P[:3, 3]) @ P[:3, :3], K, z.shape)
        depth = (sample[idx] - P[:3, 3]) @ P[:3, 2]
        buf = np.full(z.shape, 10, np.float32)
        np.minimum.at(buf, (y, x), depth)
        near = depth <= cv2.erode(buf, np.ones((3, 3), np.uint8))[y, x] + 0.003
        diff = np.minimum(abs(z[y, x] - depth), 0.022)
        return np.mean(diff[near]) if near.sum() > 200 else 1.0

    pre_up = float(T[2, :3] @ R[2])
    pre_height = d * pre_up + T[2, 3]
    tilt = Rotation.align_vectors([np.array([0.0, 0.0, 1.0])], [T[:3, :3] @ R[2]])[
        0
    ].as_matrix()
    T[:3, :] = tilt @ T[:3, :]
    T[2, 3] = table - d
    best = loss(T)
    for scale in [3.0, 1.5, 0.75, 0.375, 0.1875]:
        for _ in range(4):
            start = best
            for axis in [2, 3, 4]:
                for sign in [-1, 1]:
                    D = np.eye(4)
                    v = np.eye(3)[axis % 3] * scale * sign
                    if axis < 3:
                        D[:3, :3] = Rotation.from_rotvec(v * 0.018).as_matrix()
                    else:
                        D[:3, 3] = v * 0.003
                    new = D @ T
                    cost = loss(new)
                    if cost < best:
                        T, best = new, cost
            if start == best:
                break
    score, support = metric(T, 1)
    img = f["rgb"].copy()
    cam = transform(model, np.linalg.inv(T))
    inside, x, y = project(cam, K, z.shape)
    overlay = img.copy()
    overlay[y, x] = np.where((ids[inside] == 7)[:, None], (0, 140, 255), (0, 255, 50))
    img = cv2.addWeighted(img, 0.55, overlay, 0.45, 0)
    up = T[2, :3] @ R[2]
    height = d * up + T[2, 3]
    passed = bool(
        min(support[:3]) > 0.30
        and score > 0.50
        and pre_up > 0.998
        and abs(pre_height - table) < 0.012
    )
    return dict(
        T_base_cam=T.tolist(),
        frame="piper_base_link",
        serial=f["serial"],
        K=K.tolist(),
        q_rad=q.tolist(),
        table_height_m=float(height),
        support=support,
        candidate_passed=passed,
        hand_mount_base_m=links["hand_mount_frame"][:3, 3].tolist(),
    ), img
