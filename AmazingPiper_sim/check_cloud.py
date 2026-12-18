"""Offline regression using saved captures. Check that no fitted points became contacts."""

import json
from pathlib import Path

import numpy as np

from cloud_plan import prepare, rot


def check():
    root = Path(__file__).parent / "results"
    total = 0
    for folder, names in [
        ("cloud", ["block", "chamfer", "taper", "sphere", "cube", "cylinder", "wide"]),
        ("cloud_shift", ["chamfer", "taper"]),
    ]:
        for name in names:
            r = json.loads((root / folder / f"{name}.json").read_text())
            f = np.load(root / folder / f"{name}_views.npz")
            if name == "wide":
                assert r["mode"] == "reject" and "commands" not in r
                continue
            row = r["trials"][r["selected"]]
            p = np.vstack([f["A"], f["B"]])[row["source_indices"]]
            targets = (p - r["center_m"]) @ rot("z", r["yaw_deg"]) * 1000
            np.testing.assert_allclose(targets, row["targets_mm"], atol=1e-7)
            normals = np.array(row["normals"])
            assert np.all(normals[:-1, 0] > 0.89) and normals[-1, 0] < -0.89
            assert r["execution"]["mode_passed"]
            total += len(p)
    for views, T in [
        ([np.zeros((12, 3))], [np.eye(4)]),
        ([f["A"], f["B"] + [0.3, 0, 0]], f["T"]),
    ]:
        try:
            prepare(views, T)
        except ValueError as exc:
            assert str(exc) in ("sparse_view", "multiple_components")
        else:
            raise AssertionError("invalid cloud accepted")
    print(total, "contact targets verified")


if __name__ == "__main__":
    check()
