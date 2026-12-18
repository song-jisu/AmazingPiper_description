import json, argparse
from pathlib import Path
import numpy as np
import mujoco as mj
from scene import build, init
from shape_vision import capture, clouds, estimate, calibrate

OUT = Path(__file__).resolve().parent / "results" / "shapes"
OUT.mkdir(parents=True, exist_ok=True)
CASES = {
    "block": ("box", [0.019, 0.036, 0.031], 0.35),
    "cylinder": ("cylinder", [0.021, 0.033], 0.0),
    "sphere": ("sphere", [0.021], 0.0),
    "wide": ("box", [0.072, 0.070, 0.03], 0.15),
    "cube": ("box", [0.025] * 3, 0.0),
}


def observe(m, T):
    d = init(m)
    with mj.Renderer(m, 480, 848) as r:
        views = [capture(d, r, c) for c in "AB"]
        if T is None:
            T = calibrate(d, r, OUT)
            (OUT / "calibration.json").write_text(json.dumps(T))
    return estimate(clouds(views, T)), T


def run():
    global OUT
    from grasp import select, trial
    from model import URDF_NAME

    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--xy", type=float, nargs=2, default=[0.43, 0.13])
    parser.add_argument("--out",type=Path,default=OUT)
    args = parser.parse_args()
    OUT=args.out
    OUT.mkdir(exist_ok=True,parents=True)
    T = None
    reports = {}
    for name in args.cases:
        scene = build(args.xy, obj=CASES[name])
        (p, spec), T = observe(scene, T)
        best, report = select(p, spec)
        report.update(
            urdf=URDF_NAME, estimated_center_m=p.tolist(), estimated_shape=spec, selected=None
        )
        if best is not None:
            i, path = best
            result, frames = trial(scene, path, True)
            report.update(
                selected=i,
                execution=result,
                commands=[
                    dict(duration=t, arm_rad=q.tolist(), hand_rad=h.tolist())
                    for t, q, h in path
                ],
            )
            np.savez_compressed(
                OUT / f"{name}.npz",
                qpos=np.array([f[0] for f in frames]),
                height=[f[1] for f in frames],
                force=[f[2] for f in frames],
                stage=[f[3] for f in frames],
            )
        else:
            report["execution"] = "rejected"
        report["validation_scene"] = dict(xy=args.xy, spec=CASES[name])
        reports[name] = report
        (OUT / f"{name}.json").write_text(json.dumps(report, indent=2))
        print(name, report["selected"], report["execution"], flush=True)
    if args.video:
        from shape_movie import video

        video(OUT, args.cases, reports)


if __name__ == "__main__":
    run()
