"""Plan from two simulated RGB-D views. The evaluation scene is held out."""

import argparse
import json
from pathlib import Path

import numpy as np

import shape_demo
from grasp import select, trial
from model import URDF_NAME
from scene import build
from surface_plan import fit_shells, surface_select


def run():
    cases = dict(shape_demo.CASES)
    cases["bar"] = ("box", [0.021, 0.052, 0.032], 0.26)
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", choices=cases, nargs="+", default=list(cases))
    parser.add_argument("--xy", type=float, nargs=2, default=[0.43, 0.13])
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / "results/surface"
    )
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    shape_demo.OUT = out
    coef = fit_shells(build([0.43, 0.13]))
    T = None
    for name in args.cases:
        scene = build(args.xy, obj=cases[name])
        (p, spec), T = shape_demo.observe(scene, T)
        best, rows = surface_select(p, spec, coef)
        report = {
            "urdf": URDF_NAME,
            "estimated_center_m": p.tolist(),
            "estimated_shape": spec,
            "surface_trials": rows,
            "selected": None,
            "mode": "reject",
            "execution": None,
        }
        if best is not None:
            _, index, path = best
            report.update(mode="four", selected=index)
        else:
            fallback, info = select(p, spec)
            report["pinch"] = info
            if fallback is not None:
                index, path = fallback
                report.update(mode="pinch", selected=index)
        if report["selected"] is not None:
            res, frames = trial(scene, path, True)
            res["mode_passed"] = res["passed"] and (
                report["mode"] == "pinch" or res["four_fraction"] >= 0.95
            )
            report.update(
                execution=res,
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
        report["validation_scene"] = {"xy": args.xy, "spec": cases[name]}
        (out / f"{name}.json").write_text(json.dumps(report, indent=2))
        print(name, report["mode"], report["execution"], flush=True)


if __name__ == "__main__":
    run()
