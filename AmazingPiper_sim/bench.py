"""Compare identical motor commands in free space and against a world-fixed probe."""

import argparse, json
from pathlib import Path
import numpy as np
import mujoco as mj
from scene import build, init
from hand_dynamics import MOTORS, TIPS, step, tips, errors
from model import fk

OUT = Path(__file__).resolve().parent / "results" / "hand"
PROBE = [0.077, 0.013, 0.179, 0.021]


def command(t):
    times = [0, 0.3, 1.3, 1.7, 3.3, 4.5, 5.8, 6.4, 7.4]
    angles = [0, 0, -23, -23, 19, 19, -23, -23, 0]
    i = min(len(times) - 2, np.searchsorted(times, t, side="right") - 1)
    u = (t - times[i]) / (times[i + 1] - times[i])
    deg = angles[i] + (angles[i + 1] - angles[i]) * u**3 * (10 - 15 * u + 6 * u * u)
    return np.tile(np.radians([deg, -deg]), 4)


def forces(m, d):
    f = np.zeros(4)
    for j, c in enumerate(d.contact):
        if m.geom("probe").id in c.geom:
            other = next(i for i in c.geom if i != m.geom("probe").id)
            name = m.geom(other).name
            if not name.startswith("tip"):
                raise RuntimeError("unexpected contact")
            wrench = np.empty(6)
            mj.mj_contactForce(m, d, j, wrench)
            f[int(name[3]) - 1] += wrench[0]
    return f


def trial(probe):
    m = build([0.43, 0.13], PROBE if probe else None)
    d = init(m)
    assert (
        m.nu == 14
        and m.neq == 20
        and [m.actuator(i).name for i in range(6, 14)] == MOTORS
    )
    start = tips(d)
    records = []
    states = []
    dt = m.opt.timestep
    for i in range(round(7.4 / dt)):
        t = (i + 1) * dt
        d.ctrl[6:] = command(t)
        step(m, d)
        f = forces(m, d) if probe else np.zeros(4)
        records.append(
            np.r_[
                t,
                np.degrees(d.ctrl[6:]),
                np.degrees(d.actuator_length[6:]),
                d.actuator_force[6:],
                f,
                1000 * errors(m, d).max(),
                (tips(d) * 1000).flatten(),
            ]
        )
        if (i + 1) % round(0.04 / dt) == 0:
            states.append(d.qpos.copy())
    a = np.array(records)
    if not np.isfinite(a).all() or any(w.number for w in d.warning):
        raise RuntimeError("solver instability")
    plateau = a[(a[:, 0] > 3.8) & (a[:, 0] < 4.4)]
    displ = np.linalg.norm(a[:, 30:].reshape(-1, 4, 3) - start * 1000, axis=2)
    stats = dict(
        max_loop_mm=a[:, 29].max(),
        max_tip_travel_mm=displ.max(0).tolist(),
        mean_hold_deg=plateau[:, 9:17].mean(0).tolist(),
        mean_hold_normal_N=plateau[:, 25:29].mean(0).tolist(),
        simultaneous_s=dt * np.sum((a[:, 25] > 0.01) & (a[:, 28] > 0.01)),
        final_normal_N=float(a[-1, 25:29].sum()),
        peak_motor_Nm=np.abs(a[:, 17:25]).max(),
        hand_kg=m.body_subtreemass[m.body("r_wrist_interface").id],
    )
    header = (
        ["t_s"]
        + [k + "_" + x for k in ["cmd_deg", "actual_deg", "torque_Nm"] for x in MOTORS]
        + [x + "_normal_N" for x in TIPS]
        + ["max_loop_mm"]
        + [x + "_" + axis + "_mm" for x in TIPS for axis in "xyz"]
    )
    np.savetxt(
        OUT / ("probe.csv" if probe else "free.csv"),
        a[::10],
        delimiter=",",
        header=",".join(header),
        comments="",
        fmt="%.8g",
    )
    return m, d, np.array(states), a[79::80], stats


def independent():
    m = build([0.43, 0.13])
    d = init(m)
    base = tips(d)
    expected = fk(d.qpos[:6])
    err = (
        np.linalg.norm(
            base - np.array([expected["ah_site_" + n][:3, 3] for n in TIPS]), axis=1
        )
        * 1000
    )
    travels = []
    for k in range(8):
        d = init(m)
        for j in range(800):
            d.ctrl[6 + k] = np.radians(8) * min(1, j / 500)
            step(m, d)
        travels.append(float(1000 * np.linalg.norm(tips(d)[k // 2] - base[k // 2])))
    return dict(neutral_tip_diff_mm=err.tolist(), individual_motor_tip_mm=travels)


def movie(free, probe):
    from movie import Image, ImageDraw, ff, label, mint, white, navy, grey

    writer = ff.write_frames(
        str(OUT / "contact.mp4"),
        (1280, 720),
        fps=25,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    with mj.Renderer(free[0], 450, 640) as l, mj.Renderer(probe[0], 450, 640) as r:
        for i, row in enumerate(probe[3]):
            img = Image.new("RGB", (1280, 720), navy)
            g = ImageDraw.Draw(img)
            label(
                g,
                (30, 22),
                "AMAZING HAND   /   동일한 관절 명령과 접촉에 따른 응답",
                26,
                white,
                True,
            )
            label(g, (960, 25), f"검지 모터 1   목표 {row[1]:+.1f}°", 21, mint)
            for j, (renderer, trial_data, title) in enumerate(
                [(l, free, "자유 운동"), (r, probe, "고정 구 접촉 시험")]
            ):
                m, d, states, a, _ = trial_data
                d.qpos[:] = states[i]
                mj.mj_forward(m, d)
                renderer.update_scene(d, camera="fingers")
                img.paste(Image.fromarray(renderer.render()), (640 * j, 76))
                x = 640 * j + 26
                label(g, (x, 94), title, 23, white, True)
                label(g, (x, 556), f"검지 모터 1    {a[i, 9]:+.1f}°", 22, mint, True)
                label(
                    g,
                    (x, 608),
                    f"검지 수직항력   {a[i, 25]:.2f} N     엄지 수직항력   {a[i, 28]:.2f} N",
                    21,
                )
            label(
                g,
                (26, 674),
                "MuJoCo 모의 실험    /    구 지름 42 mm    /    힘은 접촉면의 법선 방향 성분이며 실측값이 아니다.",
                18,
                grey,
            )
            if i == 99:
                img.save(OUT / "compare.png")
            writer.send(img.tobytes())
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    free = trial(False)
    probe = trial(True)
    summary = dict(free=free[-1], probe=probe[-1], checks=independent())
    print(json.dumps(summary, indent=2))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    assert max(summary["checks"]["neutral_tip_diff_mm"]) < 1
    assert min(summary["checks"]["individual_motor_tip_mm"]) > 1
    assert probe[-1]["simultaneous_s"] > 0.5 and probe[-1]["final_normal_N"] < 0.01
    assert max(free[-1]["max_loop_mm"], probe[-1]["max_loop_mm"]) < 0.3
    if args.video:
        movie(free, probe)
