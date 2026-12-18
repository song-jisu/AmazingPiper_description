"""Replay without replanning after single-axis disturbances in simulation only."""

import json
from pathlib import Path

import numpy as np

from grasp import trial
from model import URDF_NAME
from scene import build


def replay(name):
    out = Path(__file__).parent / "results/surface"
    report = json.loads((out / f"{name}.json").read_text())
    assert report["urdf"] == URDF_NAME and report["mode"] == "four"
    path = [
        (row["duration"], np.array(row["arm_rad"]), np.array(row["hand_rad"]))
        for row in report["commands"]
    ]
    scene = report["validation_scene"]
    kind, dims, yaw = scene["spec"]
    rows = []
    for x, y, angle in [
        (0, 0, 0),
        (-3, 0, 0),
        (3, 0, 0),
        (0, -3, 0),
        (0, 3, 0),
        (0, 0, -5),
        (0, 0, 5),
    ]:
        m = build(
            np.array(scene["xy"]) + 0.001 * np.array([x, y]),
            obj=(kind, dims, yaw + np.radians(angle)),
        )
        stats, _ = trial(m, path)
        rows.append(
            dict(
                dx_mm=x,
                dy_mm=y,
                yaw_change_deg=angle,
                success=stats["passed"] and stats["four_fraction"] >= 0.95,
                **stats,
            )
        )
    assert rows[0]["success"]
    (out / f"{name}_perturbations.json").write_text(json.dumps(rows, indent=2))
    print(name, [r["success"] for r in rows])


if __name__ == "__main__":
    for name in ["block", "bar"]:
        replay(name)
