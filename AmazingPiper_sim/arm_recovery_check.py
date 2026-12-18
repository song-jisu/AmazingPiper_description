"""Read-only comparison of the J2/J3 boundary phase with pi_lab recordings."""

import json
from pathlib import Path
import numpy as np
from model import arm_names, js, check, origin, axis_matrix, vector, pose


def wrist(q):
    t = np.eye(4)
    for name, a in zip(arm_names, q, strict=True):
        j = js[name]
        t = t @ origin(j) @ pose(R=axis_matrix(vector(j.find("axis").get("xyz")), a))
    return t


def inspect(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("invalid feedback")
    # Only classify the specific sag pattern. The historical .05 rad
    # tolerance applies to measurements only, never to the target.
    if not (-0.05 <= q[1] < 0 and 0 < q[2] <= 0.05):
        raise ValueError("not the recorded J2/J3 startup pattern")
    target = q.copy()
    target[1:3] = 0
    check(dict(zip(arm_names, target, strict=True)))
    f = wrist(q)
    e = wrist(target)
    return {
        "feedback_deg": np.degrees(q).round(4).tolist(),
        "boundary_deg": np.degrees(target).round(4).tolist(),
        "flange_delta_mm": ((e[:3, 3] - f[:3, 3]) * 1000).round(3).tolist(),
        "motion_allowed": False,
    }


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--passive"]:
        from arm import passive

        print(json.dumps(inspect(passive()), indent=2))
    elif not sys.argv[1:]:
        path = Path(__file__).parent / "results/zero/session/pi_lab_home_history.json"
        rows = json.loads(path.read_text())
        count = 0
        for row in rows:
            result = inspect(np.radians(row["start_deg"]))
            if "boundary_deg" in row:
                np.testing.assert_allclose(
                    result["boundary_deg"], row["boundary_deg"], atol=0.001
                )
                count += 1
        assert count == 3
        for q in [
            [0, -0.051, 0.02, 0, 0, 0],
            [0, -0.01, 0.01, 0, 0, 4],
            [0, 0, 0, 0, 0, 0],
            [0, -0.01, np.nan, 0, 0, 0],
        ]:
            try:
                inspect(q)
            except ValueError:
                continue
            raise AssertionError("bad state accepted")
        print(
            len(rows),
            "records reviewed,",
            count,
            "boundary references matched, 4 invalid states rejected",
        )
    else:
        raise SystemExit("expected no arguments or --passive")
