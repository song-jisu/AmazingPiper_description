from simulate_pick import m, out
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from movie import label, mint, navy
import imageio_ffmpeg as ff

d = mj.MjData(m)
qs = np.load(out / "sim_only.npz")["qpos"]
writer = ff.write_frames(
    str(out / "grasp.mp4"),
    (1280, 540),
    fps=25,
    codec="libx264",
    quality=8,
    macro_block_size=1,
    output_params=["-movflags", "+faststart"],
)
writer.send(None)
for name, color in [
    ("red", [0.9, 0.12, 0.1]),
    ("blue", [0.02, 0.5, 1]),
    ("purple", [0.6, 0.25, 0.78]),
    ("purple2", [0.6, 0.25, 0.78]),
]:
    m.geom(name).rgba[:3] = color
cam = mj.MjvCamera()
mj.mjv_defaultCamera(cam)
cam.lookat[:] = [0.235, 0.02, 0.202]
cam.distance = 0.97
cam.azimuth = 112
cam.elevation = -22
close = mj.MjvCamera()
mj.mjv_defaultCamera(close)
close.distance=.275
close.azimuth=58
close.elevation=-17
with mj.Renderer(m, 440, 640) as renderer:
    for i, q in enumerate(qs):
        d.qpos[:] = q
        mj.mj_forward(m, d)
        close.lookat[:]=d.body("cube").xpos + [0,0,.034]
        img = Image.new("RGB", (1280, 540), navy)
        g = ImageDraw.Draw(img)
        label(g, (23, 15), "MuJoCo   /   실측 팔 자세에서 시작", 20, mint, True)
        label(
            g,
            (663, 15),
            "큐브 근접 시점   /   손 초기 자세는 모델 영점 가정",
            20,
            mint,
            True,
        )
        for j, c in enumerate([cam, close]):
            renderer.update_scene(d, camera=c)
            img.paste(Image.fromarray(renderer.render()), (640 * j, 48))
        h = (q[-5] - qs[0, -5]) * 1000
        label(
            g,
            (25, 503),
            f"시뮬레이션    {i / 25:.2f} s      큐브 상승량    {h:.1f} mm      |      30 mm 정육면체 · 질량 65 g 가정",
            19,
        )
        if i == 135:
            img.save(out / "lift.jpg", quality=95)
        writer.send(img.tobytes())
writer.close()
