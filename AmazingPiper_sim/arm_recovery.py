"""Piper J2/J3 boundary phase, adapted from pi_lab's posture_control.py.
No automatic home, hand, reset, teach, or limit writes. Default is receive-only.
"""

import argparse
import fcntl
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from arm_recovery_check import inspect, wrist
from model import arm_names, axis_matrix, check, cloud, js, origin, pose, vector


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def plan(q):
    inspect(q)  # Only the recorded J2 < 0, J3 > 0 sag; checks URDF target.
    dest = q.copy()
    dest[1:3] = 0.0
    require(np.max(abs(q - dest)) > np.deg2rad(0.1), "quantization only; no move")
    return dest


def transforms(q):
    t = np.eye(4)
    for name, angle in zip(arm_names, q, strict=True):
        j = js[name]
        t = (
            t
            @ origin(j)
            @ pose(R=axis_matrix(vector(j.find("axis").get("xyz")), angle))
        )
        yield t


def clearance(q, dest, hand, table):
    """Table only. Sample arm surfaces and three rigid hand hypotheses.
    No measured angle is clamped when evaluating the swept geometry.
    """
    require(
        np.isfinite(table) and -0.015 <= table <= 0.01,
        "table height outside modeled range",
    )
    require(
        hand.shape == (8,) and np.isfinite(hand).all(), "eight hand readings required"
    )
    hand_points = []
    for h in (np.zeros(8), hand, hand - np.radians([7, 5, 0, 7, 5, 7, 0, 7])):
        points, ids, tree, _ = cloud(dest, h)
        f = tree["piper_link6"]
        require(np.allclose(f, wrist(dest)), "flange frame mismatch")
        hand_points.append(points[ids == 7])
    hulls = []
    for i, f in enumerate(transforms(dest), 1):
        p = points[ids == i]
        if i == 6:
            p = np.vstack([p, *hand_points])
        local = (p - f[:3, 3]) @ f[:3, :3]
        hulls.append(local[ConvexHull(local).vertices])
    low = np.inf
    for a in np.linspace(q[1], 0.0, 21):
        for b in np.linspace(q[2], 0.0, 21):
            state = q.copy()
            state[1:3] = a, b
            for t, hull in zip(transforms(state), hulls, strict=True):
                low = min(low, (hull @ t[2, :3]).min() + t[2, 3] - table)
    require(
        np.isfinite(low) and low > 0.010, f"modeled table clearance {low * 1000:.2f} mm"
    )
    return float(low * 1000)


def settled(window, now, q, vel, dest):
    window.append((now, q.copy(), float(np.max(abs(vel)))))
    while now - window[0][0] > 0.35:
        window.popleft()
    if len(window) < 4 or now - window[0][0] < 0.25 or np.max(abs(q - dest)) > 0.002:
        return False
    span = np.ptp([v[1] for v in window], axis=0)
    return np.max(np.degrees(span)) <= 0.2 and np.median([v[2] for v in window]) <= 0.05


def monitor(start, dest, stream, emit):
    window = deque()
    prev = None
    for elapsed, q, v, idle in stream:
        require(0 <= elapsed < 20, "recovery timeout")
        require(prev is None or 0 < elapsed - prev <= 0.1, "feedback interruption")
        prev = elapsed
        require(
            q.shape == v.shape == (6,) and np.isfinite([q, v]).all(), "invalid feedback"
        )
        require(np.max(abs(v)) <= 2.5, "overspeed")
        require(
            np.all(q >= np.minimum(start, dest) - 0.012)
            and np.all(q <= np.maximum(start, dest) + 0.012),
            "unexpected joint deviation",
        )
        for i, name in enumerate(arm_names):
            limit = js[name].find("limit")
            require(
                float(limit.get("lower")) - 0.05
                <= q[i]
                <= float(limit.get("upper")) + 0.05,
                "outside measured recovery range",
            )
        emit(
            "home_limit_recovery",
            elapsed_s=elapsed,
            measured=q.tolist(),
            measured_qvel=v.tolist(),
            reference=dest.tolist(),
            sdk_speed_percent=1,
        )
        if settled(window, elapsed, q, v, dest) and idle:
            return q
    raise RuntimeError("no settled feedback")


def feedback(arm, bus):
    from passive_can import JOINT_IDS, SPEED_IDS

    data = bus.feedback(time.monotonic_ns(), max_age_s=0.1)
    stamps = []
    for i in (*JOINT_IDS, *SPEED_IDS):
        c = data["feedback_components"][f"0x{i:03X}"]
        require(c["fresh"], f"stale CAN {i:#x}")
        stamps.append(c["host_monotonic_ns"])
    require(
        not data["errors"] and max(stamps[:3]) - min(stamps[:3]) <= 25_000_000,
        "CAN pair skew/error",
    )
    q = np.array(data["q_rad"], float)
    v = np.array(data["qvel_rad_s"], float)
    require(q.shape == v.shape == (6,) and np.isfinite([q, v]).all(), "bad CAN data")
    status = arm.get_arm_status()
    drivers = [arm.get_driver_states(i) for i in range(1, 7)]
    now = time.time()
    require(
        all(r and 0 <= now - r.timestamp <= 0.15 for r in [status, *drivers]),
        "stale SDK feedback",
    )
    s = status.msg
    require(
        int(s.ctrl_mode) in (0, 1)
        and not any(map(int, [s.arm_status, s.err_code, s.teach_status])),
        "fault or teaching",
    )
    codes = [int(r.msg.foc_status_code) for r in drivers]
    require(all(c in (0, 64) for c in codes), "driver fault")
    return q, v, s, codes, min(stamps[:3])


def check_limits(arm, dest):
    check(dict(zip(arm_names, dest, strict=True)))
    for i, value in enumerate(dest, 1):
        lim = arm.get_joint_angle_vel_limits(i, timeout=0.5, min_interval=0.0)
        acc = arm.get_joint_acc_limits(i, timeout=0.5, min_interval=0.0)
        require(lim and acc, "missing firmware limits")
        lo, hi, a = (
            lim.msg.min_angle_limit,
            lim.msg.max_angle_limit,
            acc.msg.max_joint_acc,
        )
        require(
            np.isfinite([lo, hi, a]).all() and lo < hi and lo <= value <= hi and a > 0,
            "invalid firmware limits",
        )


def stationary(arm, bus, expected, enabled):
    q, v, s, codes, _ = feedback(arm, bus)
    require(
        max(abs(q - expected)) < 0.002
        and max(abs(v)) <= 0.05
        and int(s.motion_status) == 0,
        "arm not stationary at planned start",
    )
    require(codes == [64 if enabled else 0] * 6, "wrong enable state")
    if enabled:
        require(int(s.ctrl_mode) == 1, "CAN control required")
    return q


def execute(arm, bus, start, dest, activate, emit):
    require(np.array_equal(plan(start), dest), "target changed")
    check_limits(arm, dest)
    stationary(arm, bus, start, not activate)
    try:
        arm.set_speed_percent(1)
        mode_requested = time.time()
        arm.set_motion_mode("j")
        deadline = time.monotonic() + 1.0
        while True:
            q, v, s, codes, _ = feedback(arm, bus)
            require(
                codes == [0 if activate else 64] * 6
                and max(abs(q - start)) < 0.002
                and max(abs(v)) <= 0.05,
                "state changed during mode selection",
            )
            if (
                int(s.ctrl_mode) == 1
                and int(s.mode_feedback) == 1
                and arm.get_arm_status().timestamp > mode_requested
            ):
                break
            require(time.monotonic() < deadline, "CAN joint mode not confirmed")
            time.sleep(0.005)
        if activate:
            emit("enable_requested")
            issued = time.time()
            arm.enable()
            deadline = time.monotonic() + 2
            while True:
                q, v, s, codes, _ = feedback(arm, bus)
                require(
                    max(abs(q - start)) < 0.002 and max(abs(v)) <= 0.05,
                    "movement during enable",
                )
                require(
                    int(s.ctrl_mode) == 1 and int(s.mode_feedback) == 1,
                    "lost CAN joint control",
                )
                if all(codes) and all(
                    arm.get_driver_states(i).timestamp > issued for i in range(1, 7)
                ):
                    break
                require(time.monotonic() < deadline, "enable timeout")
                time.sleep(0.005)
        stationary(arm, bus, start, True)
        require(time.monotonic() < deadline, "startup deadline exceeded")
        emit("boundary_request", reference=dest.tolist())
        sent = time.monotonic_ns()
        arm.move_j(dest.tolist())

        def samples():
            last = sent
            while True:
                q, v, s, codes, stamp = feedback(arm, bus)
                require(
                    all(codes) and int(s.ctrl_mode) == 1 and int(s.mode_feedback) == 1,
                    "lost joint control",
                )
                require(
                    time.monotonic_ns() - last <= 100_000_000, "no new joint samples"
                )
                if stamp > last:
                    last = stamp
                    yield (stamp - sent) * 1e-9, q, v, int(s.motion_status) == 0
                time.sleep(0.005)

        final = monitor(start, dest, samples(), emit)
        emit("boundary_settled", measured=final.tolist())
        return final
    except BaseException:
        arm.electronic_emergency_stop()
        emit("emergency_stop_requested")
        raise


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-sdk", action="store_true", help="query only")
    mode.add_argument("--recover", action="store_true", help="already enabled arm only")
    mode.add_argument(
        "--enable-and-recover", action="store_true", help="disabled arm only"
    )
    parser.add_argument("--table-mm", type=float)
    parser.add_argument("--hand-sample", type=Path)
    args = parser.parse_args()
    moving = args.recover or args.enable_and_recover
    with Path(__file__).with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, moving)


def run(args, moving):
    from arm import CHANNEL, detect_profile, make_arm, passive
    from passive_can import PassiveCAN

    start = passive()
    dest = plan(start)
    print("feedback / boundary (deg)", np.degrees(start), np.degrees(dest))
    if not moving and not args.check_sdk:
        return
    if moving or args.hand_sample:
        if not args.hand_sample or args.table_mm is None:
            raise ValueError("provide --hand-sample and --table-mm")
        sample = json.loads(args.hand_sample.read_text())
        require(
            sample["torque_off"] is True and len(sample["samples"]) >= 20,
            "need torque-off readings",
        )
        records = [sample["servos"][str(i)] for i in range(1, 9)]
        require(
            all(r["model"] == 1029 and 0 <= r["span_deg"] <= 1 for r in records),
            "unstable or unexpected hand",
        )
        hand = np.radians([r["median_deg"] for r in records])
        print(
            "modeled clearance mm", clearance(start, dest, hand, args.table_mm * 0.001)
        )
    bus = PassiveCAN(CHANNEL)
    arm = make_arm(detect_profile())
    bus.start()
    try:
        arm.connect()
        time.sleep(0.6)
        check_limits(arm, dest)
        q, v, s, codes, _ = feedback(arm, bus)
        print(
            "driver codes",
            codes,
            "CAN mode",
            int(s.ctrl_mode),
            "velocity",
            v,
            "current deg",
            np.degrees(q),
        )
        if not moving:
            return
        require(sys.stdin.isatty(), "local operator required")
        require(
            input(
                "작업 반경·손·배선 여유, 비상정지 준비 확인 후 팔 경계 복귀는 RECOVER 입력: "
            )
            == "RECOVER",
            "cancelled",
        )
        from datetime import datetime

        age = time.time() - datetime.fromisoformat(sample["time"]).timestamp()
        require(0 <= age <= 60, "refresh hand sample")
        folder = Path(__file__).parent / "runs"
        folder.mkdir(exist_ok=True)
        path = folder / f"arm-recovery-{time.time_ns()}.jsonl"
        with path.open("x", buffering=1) as log:

            def emit(event, **fields):
                log.write(
                    json.dumps(
                        {"event": event, "time_s": time.time(), **fields},
                        allow_nan=False,
                    )
                    + "\n"
                )

            emit("preflight", q=start.tolist(), activate=args.enable_and_recover)
            final = execute(arm, bus, start, dest, args.enable_and_recover, emit)
            print("경계 복귀 완료, 팔 활성 유지", np.degrees(final))
    finally:
        bus.stop()
        arm.disconnect()


if __name__ == "__main__":
    main()
