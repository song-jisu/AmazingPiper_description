from functools import lru_cache
from PIL import Image, ImageFont, ImageDraw
import numpy as np
import mujoco as mj
import imageio_ffmpeg as ff


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-"
        + ("Bold" if bold else "Regular")
        + ".ttc",
        size,
        index=1,
    )


white = "#f2f6fc"
mint = "#62efd0"
grey = "#a8bfd2"
navy = "#091624"


def label(g, xy, s, size=22, color=white, bold=False):
    g.text(xy, s, font=font(size, bold), fill=color, anchor="lt")


def render(m, d, frames, report, out):
    w, h = 1280, 720
    intro = Image.new("RGB", (w, h), navy)
    g = ImageDraw.Draw(intro)
    label(g, (44, 36), "AMAZINGPIPER    /    MUJOCO", 19, mint, True)
    label(g, (42, 85), "두 시점에서 로봇과 큐브의 위치 추정", 36, white, True)
    for k, c in enumerate(report["cameras"]):
        x = 44 + k * 608
        pic = Image.open(out / (c["serial"] + "_registration.png")).resize(
            (584, 331), Image.Resampling.LANCZOS
        )
        intro.paste(pic, (x, 160))
        label(g, (x, 514), "CAM  " + c["serial"], 22, mint, True)
        label(g, (x + 115, 514), f"큐브 중심 오차  {c['cube_error_mm']:.2f} mm", 22)
        label(
            g,
            (x, 557),
            "XYZ   "
            + "   /   ".join(f"{p * 1000:.1f}" for p in c["cube_base_m"])
            + "  mm",
            21,
            grey,
        )
    label(
        g,
        (44, 648),
        "초록색은 팔, 주황색은 손과 어댑터의 모델 투영이다.  좌표는 로봇 베이스 기준이다.",
        21,
        grey,
    )
    writer = ff.write_frames(
        str(out / "approach.mp4"),
        (w, h),
        fps=25,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    for _ in range(70):
        writer.send(intro.tobytes())
    goal = np.array(report["motion"]["goal_m"])
    with mj.Renderer(m, h, w) as r:
        for i, row in enumerate(frames):
            d.qpos[:] = row[1 : 1 + m.nq]
            mj.mj_forward(m, d)
            r.update_scene(d, camera="demo")
            img = Image.fromarray(r.render())
            g = ImageDraw.Draw(img, "RGBA")

            def uv(p):
                a, b, z = (p - d.camera("demo").xpos) @ d.camera("demo").xmat.reshape(
                    3, 3
                )
                f = h / 2 / np.tan(np.radians(m.camera("demo").fovy[0]) / 2)
                return w / 2 - f * a / z, h / 2 + f * b / z

            x, y = uv(goal)
            g.ellipse((x - 10, y - 10, x + 10, y + 10), outline="#ffbf63", width=3)
            if i > 0:
                g.line(
                    [uv(p) for p in frames[: i + 1, -3:]],
                    fill=(98, 239, 208, 188),
                    width=3,
                )
            x, y = uv(row[-3:])
            g.ellipse((x - 6, y - 6, x + 6, y + 6), fill=mint)
            g.rectangle((0, 0, w, 72), fill=navy)
            label(g, (34, 22), "AMAZINGPIPER", 25, mint, True)
            label(g, (284, 23), "큐브 상단 35 mm 지점으로 접근", 23, white, True)
            label(g, (1100, 24), f"SIM   {row[0]:.2f} s", 20, grey)
            g.rectangle((0, 625, w, h), fill=navy)
            g.rectangle((0, 625, w * (i + 1) / len(frames), 628), fill=mint)
            label(g, (34, 657), "손 아래 가상 기준점", 22, mint, True)
            label(
                g,
                (276, 658),
                "XYZ   " + "   /   ".join(f"{p * 1000:.1f}" for p in row[-3:]) + "  mm",
                21,
            )
            label(g, (810, 657), "추정 목표까지", 21, grey)
            label(
                g,
                (988, 653),
                f"{1000 * np.linalg.norm(row[-3:] - goal):.2f} mm",
                28,
                white,
                True,
            )
            if i == len(frames) - 1:
                img.save(out / "final.png")
            writer.send(img.tobytes())
    writer.close()
