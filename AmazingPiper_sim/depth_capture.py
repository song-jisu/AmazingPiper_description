"""D435i-only readout. No CAN, serial, firmware configuration or calibration writes."""

import time
from pathlib import Path

import numpy as np
import pyrealsense2 as rs

serial = "233622076974"
out = Path("runs") / time.strftime("depth-audit-%Y%m%d-%H%M%S")
out.mkdir(exist_ok=False)
print(out, flush=True)
for w, h in [(1280, 720), (848, 480)]:
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)
    cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, 15)
    pipe = rs.pipeline()
    profile = pipe.start(cfg)
    try:
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        for _ in range(25):
            pipe.wait_for_frames()
        depths = []
        offset = []
        for _ in range(30):
            frames = pipe.wait_for_frames()
            dep = frames.get_depth_frame()
            color = frames.get_color_frame()
            offset.append(color.get_timestamp() - dep.get_timestamp())
            pair = align.process(frames)
            depths.append(np.asarray(pair.get_depth_frame().get_data()).copy())

        def K(f):
            i = f.profile.as_video_stream_profile().intrinsics
            return np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]])

        ext = dep.profile.get_extrinsics_to(color.profile)
        a = np.array(depths)
        np.savez_compressed(
            out / f"{w}.npz",
            serial=serial,
            K=K(color),
            Kd=K(dep),
            R=np.array(ext.rotation).reshape(3, 3, order="F"),
            t=ext.translation,
            rgb=np.asarray(color.get_data()),
            raw=np.asarray(dep.get_data()),
            scale=scale,
            depths=a,
            offset=offset,
        )
        print(w, scale, K(color), np.mean(a > 0), flush=True)
    finally:
        pipe.stop()
