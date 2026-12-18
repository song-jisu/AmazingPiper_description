"""Verify contact provenance, show actual cloud samples, and replay held-out grasps."""

import json
from pathlib import Path

import numpy as np

from cloud_plan import rot
from movie import Image, ImageDraw, ff, grey, label, mint, navy, white
from surface_movie import colors, names, render


def evidence(out, name, title):
    f = np.load(out / f"{name}_views.npz")
    r = json.loads((out / f"{name}.json").read_text())
    row = r["trials"][r["selected"]]
    xyz = (np.vstack([f["A"], f["B"]]) - r["center_m"]) @ rot("z", r["yaw_deg"]) * 1000
    ids = row["source_indices"]
    np.testing.assert_allclose(xyz[ids], row["targets_mm"], atol=1e-7)
    image = Image.new("RGB", (1280, 720), navy)
    g = ImageDraw.Draw(image)
    label(g, (45, 30), "AMAZINGPIPER    /    RGB-D     +90°", 18, mint, True)
    label(g, (44, 69), title + "   ·   관측점에서 선택한 접촉 목표", 32, white, True)
    for col, (axes, header) in enumerate(
        [([0, 1], "위에서 본 점군"), ([1, 2], "비스듬히 본 점군")]
    ):
        x0 = 330 + col * 615
        label(g, (x0 - 228, 143), header, 21, grey)
        projection = np.eye(3) if col == 0 else rot("y", 23)
        uv = (xyz @ projection)[:, axes] * [4.45, -4.45] + [x0, 395]
        for j, (x, y) in enumerate(uv):
            g.ellipse(
                (x - 1.4, y - 1.4, x + 1.4, y + 1.4),
                fill="#46859c" if j < len(f["A"]) else "#94c0ce",
            )
        for j, (x, y) in enumerate(uv[ids]):
            color = colors[j]
            dx, dy = (np.asarray(row["normals"][j]) @ projection)[axes] * [42, -42]
            g.line((x, y, x + dx, y + dy), fill=color, width=4)
            g.ellipse(
                (x - 10, y - 10, x + 10, y + 10), fill=color, outline=navy, width=3
            )
    for j, c in enumerate(colors):
        label(g, (52 + j * 144, 650), "● " + names[j], 22, c, True)
    label(g, (680, 650), f"관측점 {len(xyz):,}개    /    선은 표면 법선 방향", 21, grey)
    return image


def run():
    out = Path(__file__).parent / "results/cloud"
    writer = ff.write_frames(
        str(out / "cloud.mp4"),
        (1280, 720),
        fps=25,
        codec="libx264",
        quality=8,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for name, title in [
            ("chamfer", "모서리를 깎은 물체"),
            ("taper", "위로 갈수록 좁아지는 물체"),
        ]:
            img = evidence(out, name, title)
            img.save(out / f"{name}_targets.png")
            for _ in range(65):
                writer.send(img.tobytes())
            for frame in render(out, name, title):
                writer.send(frame.tobytes())
    finally:
        writer.close()


if __name__ == "__main__":
    run()
