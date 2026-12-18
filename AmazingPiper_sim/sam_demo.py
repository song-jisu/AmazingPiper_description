"""Offline SAM perception and robust planning. Never sends commands to hardware."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np

from cloud_demo import cases
from completion import cube_fit, masked_points
from fusion import aligned_depth
from sam_mask import Segmenter
from scene import build, init
from shape_vision import capture

root = Path(__file__).parent / "results"
out = root / "sam"
out.mkdir(exist_ok=True)


def scene(name):
    m = build([0.43, 0.13], obj=cases["cube" if name == "blue" else name])
    if name == "blue":
        m.geom("target").rgba[:3] = [0.06, 0.32, 0.93]
    return m


def frame(name):
    if name == "recording":
        f = np.load(root / "zero/rgbd.npz")
        T = np.array(
            json.loads((root / "real_check/105905/candidate.json").read_text())[
                "T_base_cam"
            ]
        )
        return f, T, (806, 588)
    m = scene(name)
    with mj.Renderer(m, 480, 848) as renderer:
        f = capture(init(m), renderer, "A")
    T = np.load(root / "cloud/block_views.npz")["T"][0]
    return f, T, (510, 263)


def perceive(segmenter, name, prompt=None, external=None, cube=False):
    if external is None:
        f, T, point = frame(name)
    else:
        f, T = external
        point = prompt
    z, burst = aligned_depth(f)
    if f["rgb"].shape[:2] != z.shape or f["K"].shape != (3, 3) or T.shape != (4, 4):
        raise ValueError("expected aligned BGR and metric depth with K and T_base_cam")
    region, info = segmenter.predict(f["rgb"], prompt or point)
    fit = (
        cube_fit(z, f["K"], T, region, depth_weight="adaptive", burst=burst)
        if cube or name in ("recording", "blue", "cube")
        else None
    )
    P = masked_points(z, f["K"], T, region)
    np.savez_compressed(
        out / f"{name}.npz", P=P, T=T, mask=region, bgr=f["rgb"], depth=z, K=f["K"]
    )
    record = {"sam": info, "cube_fit": fit, "motion_allowed": False}
    (out / f"{name}_mask.json").write_text(json.dumps(record, indent=2))
    return record, {"P": P, "T": T}


def main():
    import argparse

    from robust_sam import run
    from surface_plan import fit_shells

    available = [
        "recording",
        "cube",
        "blue",
        "block",
        "chamfer",
        "taper",
        "cylinder",
        "sphere",
    ]
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", choices=available, nargs="+", default=available)
    parser.add_argument("--point", type=int, nargs=2, help="one foreground pixel, x y")
    parser.add_argument("--masks-only", action="store_true")
    parser.add_argument(
        "--capture",
        type=Path,
        help="aligned NPZ with rgb (BGR), K, z (metres) or depths + scale",
    )
    parser.add_argument("--calibration", type=Path, help="JSON containing T_base_cam")
    parser.add_argument(
        "--cube", action="store_true", help="external target is an upright cube"
    )
    args = parser.parse_args()
    external = None
    if args.capture:
        if not args.calibration or not args.point:
            parser.error("--capture requires --calibration and --point")
        args.cases = ["external"]
        external = (
            np.load(args.capture),
            np.array(json.loads(args.calibration.read_text())["T_base_cam"]),
        )
    elif args.calibration or args.cube:
        parser.error("--calibration and --cube are for --capture")
    if args.point and len(args.cases) != 1:
        parser.error("--point requires one case")
    segmenter = Segmenter()
    coef = None if args.masks_only else fit_shells(build([0.4, 0]))
    for name in args.cases:
        try:
            data = perceive(segmenter, name, args.point, external, args.cube)
        except ValueError as exc:
            rejected = {"reason": str(exc), "selected": None, "motion_allowed": False}
            (out / f"{name}.json").write_text(json.dumps(rejected))
            print(name, rejected, flush=True)
            continue
        print(name, data[0], flush=True)
        if not args.masks_only:
            run(out, name, coef, data)


if __name__ == "__main__":
    main()
