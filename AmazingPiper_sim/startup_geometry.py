"""Offline geometry diagnostic only. No control interface, no joint limit changes."""

import numpy as np
from model import cloud, arm_names, js, origin, pose, axis_matrix, vector, check


def flange(q):
    # Evaluate the measured state as geometry, never as a command.
    t = np.eye(4)
    for name, a in zip(arm_names, q, strict=True):
        j = js[name]
        t = t @ origin(j) @ pose(R=axis_matrix(vector(j.find("axis").get("xyz")), a))
    return t


q0 = np.radians([0.405, -2.18, 1.317, -6.639, 25.77, -43.778])
home = np.radians([0.664, 69.349, -54.981, -0.546, 66.240, 1.146])
for h in [
    np.zeros(8),
    np.radians([-18.75, -48.34, -8.79, -45.12, 5.57, -42.77, 85.84, -79.69]),
]:
    try:
        p, i, t, n = cloud(home, h)
    except ValueError as e:
        print(e)
        continue
    f = t["piper_link6"]
    assert np.allclose(f, flange(home))
    local = (p[i == 7] - f[:3, 3]) @ f[:3, :3]
    print("hypothetical finger angles", np.degrees(h))
    for name, target in [
        ("legacy", home),
        ("boundary", np.r_[q0[0], 0.0, 0.0, q0[3:]]),
        ("interior", np.r_[q0[0], np.radians([1, -1]), q0[3:]]),
    ]:
        check(dict(zip(arm_names, target, strict=True)))
        z = []
        for q in np.linspace(q0, target, 101):
            F = flange(q)
            z.append(1000 * ((local @ F[2, :3]).min() + F[2, 3] + 0.015))
        print(name, "start / min / end mm", np.round([z[0], min(z), z[-1]], 2))
