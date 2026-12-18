"""Offline clearance scenarios only. Not a motion controller or safety certificate."""

import json
from pathlib import Path

import numpy as np

from arm_recovery_check import inspect, wrist
from model import cloud

out = Path(__file__).parent / "results/zero/session"
start = np.radians([0.405, -2.18, 1.317, -6.639, 25.77, -43.778])
boundary = np.radians(inspect(start)["boundary_deg"])
raw = json.loads((out / "133833.json").read_text())["servos"]
angles = np.radians([raw[str(i)]["median_deg"] for i in range(1, 9)])
poses = {
    "zero": np.zeros(8),
    "uncorrected": angles,
    "example_offsets": angles - np.radians([7, 5, 0, 7, 5, 7, 0, 7]),
}
result = {
    "motion_allowed": False,
    "table_z_m": -0.015,
    "assumptions": "Sampled visual geometry, rigid fingers. No enabling transient, cables, obstacles or self-collision modeled.",
    "scenarios": {},
}
for name, h in poses.items():
    p, ids, t, _ = cloud(boundary, h)
    flange = t["piper_link6"]
    assert np.allclose(wrist(boundary), flange)
    hand = (p[ids == 7] - flange[:3, 3]) @ flange[:3, :3]
    cases = {}
    for order in ["simultaneous", "J2_first", "J3_first"]:
        mid = (start + boundary) / 2
        if order != "simultaneous":
            mid = start.copy()
            mid[1 if order == "J2_first" else 2] = 0.0
        heights = []
        for q in np.vstack(
            [np.linspace(start, mid, 51), np.linspace(mid, boundary, 51)]
        ):
            f = wrist(q)
            heights.append(float(1000 * ((hand @ f[2, :3]).min() + f[2, 3] + 0.015)))
        cases[order] = {
            "start_mm": heights[0],
            "minimum_mm": min(heights),
            "end_mm": heights[-1],
        }
    result["scenarios"][name] = cases
print(json.dumps(result, indent=2))
(out / "recovery_sweep.json").write_text(json.dumps(result, indent=2))
