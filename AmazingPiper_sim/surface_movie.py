"""Render recorded validation trajectories with contact force readouts."""

import json
from pathlib import Path

from PIL import ImageColor

from model import URDF_NAME
from movie import Image, ImageDraw, ff, grey, label, mint, mj, navy, np, white
from scene import build, init

colors = ["#ff627d", "#65ceff", "#7de1a4", "#ffbe55"]
names = ["검지", "중지", "약지", "엄지"]


def render(out, case, title):
    rep = json.loads((out / f"{case}.json").read_text())
    assert rep["urdf"] == URDF_NAME
    data = np.load(out / f"{case}.npz")
    spec = rep["validation_scene"]
    m = build(spec["xy"], obj=spec["spec"])
    d = init(m)
    for i, c in enumerate(colors):
        for part in ["proximal", "distal"]:
            m.geom(f"tip{i + 1}_{part}_shell").rgba[:3] = (
                np.array(ImageColor.getrgb(c)) / 255
            )
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [*spec["xy"], 0.074]
    cam.distance = 0.365
    cam.elevation = -18
    cam.azimuth = 35
    with mj.Renderer(m, 540, 816) as renderer:
        for j, q in enumerate(data["qpos"]):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera=cam)
            img = Image.new("RGB", (1280, 720), navy)
            img.paste(Image.fromarray(renderer.render()), (0, 98))
            g = ImageDraw.Draw(img)
            label(g, (32, 18), "AMAZINGPIPER    /    MUJOCO     +90°", 17, mint, True)
            label(g, (30, 48), title, 29, white, True)
            stage = ["접근", "하강", "닫기", "안정화", "들기", "유지"][
                int(data["stage"][j])
            ]
            label(g, (864, 50), f"{stage}    {(j + 1) * 0.04:.2f} s", 25, white, True)
            label(g, (865, 134), "손가락별 접촉 법선력", 23, white, True)
            for i, (color, name, f) in enumerate(zip(colors, names, data["force"][j])):
                y = 205 + 80 * i
                label(g, (865, y), name, 20, color, True)
                label(g, (1130, y), f"{f:.2f} N", 20, white)
                g.rounded_rectangle((865, y + 32, 1215, y + 42), 5, fill="#233849")
                if f > 0.001:
                    g.rounded_rectangle(
                        (865, y + 32, 865 + 350 * min(1, f / 4), y + 42), 5, fill=color
                    )
            label(g, (865, 544), "물체 상승량", 20, grey)
            label(g, (1040, 533), f"{data['height'][j]:.1f} mm", 32, mint, True)
            label(
                g,
                (32, 668),
                "가상 RGB-D 2대    /    물체 질량 65 g    /    접촉력은 시뮬레이션 값",
                20,
                grey,
            )
            if j == 147:
                img.save(out / f"{case}.png")
            yield img


def video(out):
    writer = ff.write_frames(
        str(out / "four.mp4"),
        (1280, 720),
        fps=25,
        codec="libx264",
        quality=8,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for case, title in [
            ("block", "회전 직육면체    38 × 72 × 62 mm"),
            ("bar", "긴 직육면체    42 × 104 × 64 mm"),
        ]:
            for img in render(out, case, title):
                writer.send(img.tobytes())
    finally:
        writer.close()


if __name__ == "__main__":
    video(Path(__file__).parent / "results/surface")
