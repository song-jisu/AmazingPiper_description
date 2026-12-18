"""Plot horizontal cross-sections in each computed grasp frame."""

import json
from pathlib import Path

import numpy as np

from movie import Image, ImageDraw, grey, label, mint, navy, white

out = Path(__file__).parent / "results/single"
im = Image.new("RGB", (1320, 625), navy)
g = ImageDraw.Draw(im)
gold = "#ffb85a"
label(g, (36, 26), "단일 RGB-D 시점   /   물체 중간 높이의 파지 단면", 31, white, True)
label(g, (40, 84), "●  관측된 표면", 21, mint)
label(g, (260, 84), "●  추정한 표면", 21, gold)
label(g, (495, 84), "◯  접촉 목표점", 21, white)
for j, (name, title) in enumerate(
    [("cube", "큐브"), ("cylinder", "원기둥"), ("chamfer", "모서리를 깎은 물체")]
):
    r = json.loads((out / f"{name}.json").read_text())
    t = r["trials"][r["selected"]]
    assert r["execution"]["mode_passed"]
    x = 220 + 440 * j
    g.rounded_rectangle((x - 200, 134, x + 200, 563), 15, fill="#12293c")
    label(g, (x - 174, 153), title, 23, white, True)
    points = np.asarray(r["samples_mm"])
    factor = 280 / np.ptp(points, axis=0).max()

    def project(p, x=x, factor=factor):
        return x + p[0] * factor, 358 - p[1] * factor

    for p, obs in zip(points, r["observed"]):
        a, b = project(p)
        g.ellipse((a - 3, b - 3, a + 3, b + 3), fill=mint if obs else gold)
    for p, src in zip(t["targets_mm"], t["sources"]):
        a, b = project(p)
        g.ellipse(
            (a - 11, b - 11, a + 11, b + 11),
            fill=mint if src == "observed" else gold,
            outline=white,
            width=3,
        )
    label(
        g,
        (x - 174, 522),
        f"목표점 {len(t['sources'])}개 중 {t['sources'].count('predicted')}개 추정",
        19,
        grey,
    )
label(
    g,
    (36, 586),
    "가상 카메라 A의 관측을 사용했다. 각 단면의 축척은 서로 다르다.",
    19,
    grey,
)
im.save(out / "completion.png")
