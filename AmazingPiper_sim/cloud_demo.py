"""Two-view held-out evaluation of the unlabelled point planner."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from model import URDF_NAME
from scene import build, init
from shape_demo import CASES
from shape_vision import calibrate, capture, clouds


def mesh(taper):
    # Asymmetric chamfered prism, optionally narrowing towards the top.
    xy = np.array(
        [
            [20, -37],
            [20, 34],
            [12, 46],
            [-8, 46],
            [-21, 32],
            [-21, -31],
            [-15, -43],
            [11, -43],
        ]
    )
    return (
        "mesh",
        [
            [x * (1 - taper * t) / 1000, y * (1 - 0.06 * t) / 1000, z / 1000]
            for t, z in [(0, -32), (1, 32)]
            for x, y in xy
        ],
        0.30,
    )


cases = {**CASES, "chamfer": mesh(0), "taper": mesh(0.23)}


def observe(m, T, out):
    d = init(m)
    with mj.Renderer(m, 480, 848) as r:
        if T is None:
            T = calibrate(d, r, out)
        views = [capture(d, r, c) for c in "AB"]
    return clouds(views, T), T


def run():
    from cloud_plan import select_cloud
    from grasp import trial
    from surface_plan import fit_shells

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / "results/cloud"
    )
    parser.add_argument("--cases", nargs="+", choices=cases, default=list(cases))
    parser.add_argument("--xy", nargs=2, type=float, default=[0.43, 0.13])
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    T = None
    coef = fit_shells(build([0.4, 0]))
    for name in args.cases:
        scene = build(args.xy, obj=cases[name])
        views, T = observe(scene, T, out)
        np.savez(out / f"{name}_views.npz", A=views[0], B=views[1], T=T)
        best, r = select_cloud(views, T, coef)
        r.update(urdf=URDF_NAME, selected=None, mode="reject", execution=None)
        if best is not None:
            _, i, path = best
            row = r["trials"][i]
            mode = row["mode"]
            stats, frames = trial(scene, path, True)
            stats["mode_passed"] = stats["passed"] and (
                mode == "pinch" or stats["four_fraction"] >= 0.95
            )
            r.update(
                selected=i,
                mode=mode,
                execution=stats,
                commands=[
                    {"duration": t, "arm_rad": q.tolist(), "hand_rad": h.tolist()}
                    for t, q, h in path
                ],
            )
            np.savez_compressed(
                out / f"{name}.npz",
                **dict(
                    zip(
                        ["qpos", "height", "force", "stage"],
                        map(np.array, zip(*frames)),
                    )
                ),
            )
        r["validation_scene"] = {"xy": args.xy, "spec": cases[name]}
        (out / f"{name}.json").write_text(json.dumps(r, indent=2))
        print(
            name,
            r["mode"],
            r.get("reason"),
            (r["execution"] or {}).get("mode_passed"),
            flush=True,
        )


if __name__ == "__main__":
    run()
