import json
import numpy as np
import mujoco as mj
from movie import Image, ImageDraw, ff, label, mint, navy, grey, white
from scene import build, init

names = dict(
    block="회전 직육면체",
    cube="정육면체",
    sphere="구",
    cylinder="원기둥",
    wide="대형 직육면체",
)


def tiles(out, name, report):
    spec = report["validation_scene"]
    i = report["selected"]
    m = build(spec["xy"], obj=spec["spec"])
    d = init(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [*spec["xy"], 0.081]
    cam.distance = 0.43
    cam.elevation = -14
    cam.azimuth = -74
    frames = []
    if i is not None:
        data = np.load(out / f"{name}.npz")
        cam.azimuth = report["candidates"][i]["yaw_deg"] - 90
    with mj.Renderer(m, 320, 640) as r:
        for j in range(151 if i is not None else 1):
            if i is not None:
                d.qpos[:] = data["qpos"][j]
                mj.mj_forward(m, d)
            r.update_scene(d, camera=cam)
            img = Image.fromarray(r.render())
            g = ImageDraw.Draw(img, "RGBA")
            g.rectangle([0, 0, 640, 40], fill=(8, 21, 34, 215))
            label(g, (20, 10), names[name], 19, white, True)
            text = (
                f"상승량   {data['height'][j]:.1f} mm" if i is not None else "후보 없음"
            )
            label(g, (405, 10), text, 18, mint, True)
            frames.append(img)
    return frames


def video(out, cases, reports=None):
    if reports is None:
        reports = {n: json.loads((out / f"{n}.json").read_text()) for n in cases}
    active = [n for n, v in reports.items() if v["selected"] is not None]
    writer = ff.write_frames(
        str(out / "grasp.mp4"),
        (1280, 800),
        fps=25,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    for ix in range(0, len(active), 4):
        batch = active[ix : ix + 4]
        panels = [tiles(out, n, reports[n]) for n in batch]
        for j in range(151):
            img = Image.new("RGB", (1280, 800), navy)
            g = ImageDraw.Draw(img)
            label(
                g,
                (26, 24),
                "AMAZINGPIPER    /    물체 형상에 따른 파지 시험",
                25,
                white,
                True,
            )
            label(
                g,
                (1000, 25),
                (
                    "접근"
                    if j < 75
                    else "손가락 닫기"
                    if j < 104
                    else "들어 올리기"
                    if j < 135
                    else "유지"
                )
                + f"    {(j + 1) / 25:.2f} s",
                20,
                mint,
            )
            for k, panel in enumerate(panels):
                img.paste(panel[j], (640 * (k % 2), 72 + 320 * (k // 2)))
            g.rectangle([0, 712, (j + 1) * 1280 / 151, 715], fill=mint)
            label(
                g,
                (26, 744),
                "MuJoCo    /    엄지와 검지의 접촉으로 들어 올리기    /    유지 기준 45 mm 이상",
                20,
                grey,
            )
            writer.send(img.tobytes())
            if j == 146:
                img.save(out / "grasp.png")
    img = Image.new("RGB", (1280, 800), navy)
    g = ImageDraw.Draw(img)
    label(g, (52, 53), "형상별 파지 판정", 35, white, True)
    for x, col in zip(
        [52, 355, 620, 940],
        ["대상", "추정 폭 또는 지름", "손 위치 보정값¹", "유지 중 최소 상승량"],
    ):
        label(g, (x, 154), col, 21, mint, True)
    for k, (name, rep) in enumerate(reports.items()):
        i = rep["selected"]
        c = rep["candidates"][i or 0]
        result = rep["execution"]
        row = [
            names[name],
            f"{c['width_mm']:.1f} mm",
            f"{c['offset_mm']:.0f} mm" if i is not None else "선택 보류",
            f"{result['min_hold_mm']:.1f} mm" if i is not None else "미실행",
        ]
        y = 225 + 80 * k
        g.line([52, y - 20, 1228, y - 20], fill="#324557")
        for x, t in zip([52, 355, 620, 940], row):
            label(g, (x, y), t, 24, white)
    label(
        g,
        (52, 667),
        "¹ 파지 기준 좌표계의 X축을 따라 설정한 파지 중심 위치",
        19,
        grey,
    )
    label(
        g,
        (52, 710),
        "가상 물체 질량 65 g    /    유지 시간 0.65 s    /    시뮬레이션 결과",
        19,
        grey,
    )
    for _ in range(90):
        writer.send(img.tobytes())
    writer.close()
