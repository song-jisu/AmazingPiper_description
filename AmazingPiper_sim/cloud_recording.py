"""Check point coverage on a stored, single-camera capture. No hardware access."""

import json
from pathlib import Path

import cv2
import numpy as np

from cloud_plan import prepare
from vision import transform, xyz


def check():
    root = Path(__file__).parent / "results"
    f = np.load(root / "zero/rgbd.npz")
    T = np.array(
        json.loads((root / "real_check/105905/candidate.json").read_text())[
            "T_base_cam"
        ]
    )
    b, g, r = cv2.split(f["rgb"])
    mask = (r > 100) & (g < 115) & (b < 75) & (r.astype(float) > 1.7 * g)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    points = xyz(f["z"], f["K"])
    report = []
    for i, (x, y, w, h, count) in enumerate(stats):
        if i == 0 or count < 80:
            continue
        p = transform(points[labels == i], T)
        entry = {
            "roi_xywh": list(map(int, [x, y, w, h])),
            "pixels": int(count),
            "motion_allowed": False,
        }
        try:
            geometry = prepare([p], [T])
            entry.update(
                coverage="single_view_unverified", width_mm=2 * geometry["half"][0]
            )
        except ValueError as exc:
            entry.update(coverage=str(exc))
        report.append(entry)
    (root / "cloud").mkdir(exist_ok=True)
    (root / "cloud/recording_check.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    check()
