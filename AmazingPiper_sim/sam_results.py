"""Diagnostic plot and verification of the four hypotheses for each selected path."""

import json
from pathlib import Path

import cv2
import numpy as np

from movie import Image, ImageDraw, grey, label, mint, navy, white

out = Path(__file__).parent / "results/sam"
image = Image.new("RGB", (1320, 592), navy)
d = ImageDraw.Draw(image)
label(d, (32, 24), "SAM ViT-B    /    한 점을 지정해 분리한 물체", 29, white, True)
for i, (case, title) in enumerate(
    [
        ("recording", "D435i  ·  저장 영상"),
        ("blue", "가상 장면  ·  파란 큐브"),
        ("taper", "가상 장면  ·  비정형 물체"),
    ]
):
    f = np.load(out / f"{case}.npz")
    x, y = json.loads((out / f"{case}_mask.json").read_text())["sam"]["prompt_xy"]
    mask = f["mask"][y - 50 : y + 50, x - 50 : x + 50]
    rgb = f["bgr"][y - 50 : y + 50, x - 50 : x + 50, ::-1].copy()
    tile = Image.fromarray(rgb).resize((400, 400))
    contours, _ = cv2.findContours(
        mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    draw = ImageDraw.Draw(tile)
    for c in contours:
        points = [tuple(pt * 4 + 2) for pt in c[:, 0]]
        draw.line(points + points[:1], fill=mint, width=3)
    draw.ellipse((195, 195, 207, 207), fill=white, outline=navy, width=2)
    image.paste(tile, (24 + 436 * i, 130))
    label(d, (26 + 436 * i, 85), title, 22, white, True)
label(d, (30, 550), "흰 점은 입력 위치, 민트색 선은 SAM이 추정한 경계이다.", 19, grey)
image.save(out / "segmentation.png")
summary = {}
for case in [
    "recording",
    "cube",
    "blue",
    "block",
    "chamfer",
    "taper",
    "cylinder",
    "sphere",
]:
    r = json.loads((out / f"{case}.json").read_text())
    assert not r["motion_allowed"]
    if r["selected"] is None:
        summary[case] = {"reason": r.get("reason", "no_robust_candidate")}
        continue
    row = r["trials"][r["selected"]]
    assert (
        row["passed"]
        and len(row["variants"]) == 3
        and all(v["ok"] for v in row["variants"].values())
    )
    summary[case] = {
        "mode": row["mode"],
        "passed": r["execution"]["mode_passed"],
        "hold_mm": r["execution"]["min_hold_mm"],
        "worst_model_mm": min(
            v["min_hold_mm"] for v in [row, *row["variants"].values()]
        ),
    }
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(summary)
