"""Counterfactual cube grasp only; cannot actuate hardware."""

import json
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
import scene
from grasp import plan, trial
from completion import TABLE, rot

out = Path(__file__).parent
f = np.load(out / "scene.npz")
scene.Q0[:] = f["q"]
objects = json.loads((out / "fit.json").read_text())
target = objects["orange"]
seg = np.load(out / "target.npz")
K = f["K"]
T = seg["T"]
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
    return best.x


x, y, theta = fixed(seg["mask"], target)
p = np.array([x, y, 0])


def xml(root, **kw):
    for name, obj in objects.items():
        if name == "orange":
            continue
        ET.SubElement(
            root.find("worldbody"),
            "geom",
            name=name,
            type="box",
            size=".018 .018 .018",
            pos=scene.vec([*obj["center_m"][:2], 0.003]),
            euler=scene.vec([0, 0, np.radians(obj["yaw_mod90_deg"])]),
        )
    return ET.tostring(root, **kw)


def build(delta):
    with patch.object(scene, "tostring", xml):
        return scene.build(
            p[:2] + np.array(delta) * 0.001, obj=("box", [0.015] * 3, np.radians(theta))
        )


m = build([0, 0])


def run():
    rows = []
    result = dict(
        motion_allowed=False,
        assumed_neutral_hand=True,
        mass_g=65,
        side_mm=side,
        initial_q_rad=scene.Q0.tolist(),
        xy_mm=(p[:2] * 1000).tolist(),
        yaw_deg=theta,
        perception=target["planning"],
        trials=rows,
    )
    print(result, flush=True)
    for yaw in [theta, theta - 90, theta + 90]:
        for offset, close in [(70, 18), (77, 18), (83, 18), (70, 16), (73, 20)]:
            row = dict(yaw_deg=yaw, offset_mm=offset, close_deg=close)
            rows.append(row)
            try:
                path = plan(
                    m,
                    p,
                    np.radians(yaw),
                    27,
                    [offset / 1000, 0.015, 0.179],
                    -12,
                    close,
                    close,
                    adaptive=row,
                )
            except ValueError as e:
                row["reject"] = str(e)
                continue
            prev = scene.Q0
            for dt, q, h in path:
                if np.any(abs(q - prev) * 1.875 / dt > [5, 5, 5, 5, 5, 3]):
                    row["reject"] = "speed"
                    break
                prev = q
            if "reject" in row:
                continue
            stats, frames = trial(m, path, True)
            row.update(stats)
            print(
                yaw,
                offset,
                close,
                stats["passed"],
                stats["min_hold_mm"],
                stats["forbidden_contacts"],
                flush=True,
            )
            if stats["passed"] and "selected" not in result:
                result["selected"] = len(rows) - 1
                np.savez_compressed(
                    out / "sim_only.npz", qpos=np.array([a[0] for a in frames])
                )
                result["perturbations"] = [
                    dict(delta_mm=d, **trial(build(d), path)[0])
                    for d in [[-3, 0], [3, 0], [0, 3], [0, -3]]
                ]
    (out / "simulation.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
