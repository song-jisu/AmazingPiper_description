"""Offline planning only. Pose, colour and mesh of the evaluation object are held out."""

import json
from pathlib import Path

import numpy as np

from cloud_plan import rot, select_geometry
from completion import infer
from grasp import trial
from scene import build
from surface_plan import fit_shells


def variants(g, camera):
    # Displace only the far half along the closing axis. Retain the near face.
    R = rot("z", np.degrees(g["yaw"]))
    xyz = g["hull"] @ R
    sign = 1 if ((camera - g["p"]) @ R)[0] < 0 else -1
    far = np.maximum(sign * xyz[:, 0], 0)
    far /= far.max()
    z = xyz[:, 2] / np.max(abs(xyz[:, 2]))
    for label, delta in [
        ("narrow_2mm", -2.0),
        ("wide_2mm", 2.0),
        ("slope_3mm", -3 * z),
    ]:
        changed = xyz.copy()
        changed[:, 0] += sign * far * delta / 1000
        yield label, build(g["p"][:2], obj=("mesh", changed @ R.T, 0.0))


def plan(P, T, fit, coef):
    g, meta = infer(P, T[:3, 3], fit)
    best, r = select_geometry(g, coef, list(variants(g, T[:3, 3])))
    for row in r["trials"]:
        row["sources"] = [
            "observed" if meta["observed"][i] else "predicted"
            for i in row.pop("source_indices")
        ]
    r.update(meta, selected=None)
    if best:
        _, i, path = best
        r.update(
            selected=i,
            commands=[
                {"duration": t, "arm_rad": q.tolist(), "hand_rad": h.tolist()}
                for t, q, h in path
            ],
        )
    return best, r


def run(out, name, coef, data=None):
    from sam_demo import scene

    if data is None:
        rec = json.loads((out / f"{name}_mask.json").read_text())
        f = np.load(out / f"{name}.npz")
    else:
        rec, f = data
    try:
        best, r = plan(f["P"], f["T"], rec["cube_fit"], coef)
    except ValueError as exc:
        if str(exc) not in (
            "sparse",
            "cube_inconsistent",
            "curvature_mismatch",
            "low",
            "unsupported_curve",
            "ambiguous_outline",
        ):
            raise
        best = None
        r = {"selected": None, "reason": str(exc)}
    r.update(rec, execution=None)
    if best and name not in ("recording", "external"):
        _, i, path = best
        stats, frames = trial(scene(name), path, True)
        stats["mode_passed"] = stats["passed"] and (
            r["trials"][i]["mode"] == "pinch" or stats["four_fraction"] >= 0.95
        )
        r["execution"] = stats
        np.savez_compressed(
            out / f"{name}_motion.npz",
            **dict(
                zip(["qpos", "height", "force", "stage"], map(np.array, zip(*frames)))
            ),
        )
    (out / f"{name}.json").write_text(json.dumps(r, indent=2))
    print(
        name,
        r.get("reason"),
        r["selected"],
        (r["execution"] or {}).get("mode_passed"),
        flush=True,
    )


if __name__ == "__main__":
    import sys

    out = Path(__file__).parent / "results/sam"
    coef = fit_shells(build([0.4, 0]))
    for name in sys.argv[1:]:
        run(out, name, coef)
