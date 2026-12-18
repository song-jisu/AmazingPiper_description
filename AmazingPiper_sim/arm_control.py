"""Separate arm power and status commands. No trajectory, gripper or reset API."""

import argparse
import fcntl
import time
from pathlib import Path

import numpy as np


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def state(a):
    s = a.get_arm_status()
    q = a.get_joint_angles()
    drivers = [a.get_driver_states(i) for i in range(1, 7)]
    now = time.time()
    require(
        all(r is not None and 0 <= now - r.timestamp <= 0.15 for r in [s, q, *drivers]),
        "stale SDK feedback",
    )
    angles = np.array(q.msg, float)
    require(angles.shape == (6,) and np.isfinite(angles).all(), "invalid angles")
    codes = [int(r.msg.foc_status_code) for r in drivers]
    return s.msg, angles, codes, min(r.timestamp for r in [s, q, *drivers])


def show(snapshot):
    s, q, codes, _ = snapshot
    print("joint_deg", np.round(np.degrees(q), 3).tolist())
    print("enabled", [bool(c & 64) for c in codes], "driver_codes", codes)
    print(
        "ctrl_mode",
        int(s.ctrl_mode),
        "arm_status",
        int(s.arm_status),
        "err_code",
        int(s.err_code),
        flush=True,
    )


def healthy(snapshot, start):
    s, q, codes, _ = snapshot
    require(
        int(s.ctrl_mode) in (0, 1)
        and not any(
            map(int, [s.arm_status, s.err_code, s.motion_status, s.teach_status])
        ),
        "fault, motion or teaching",
    )
    require(all(c in (0, 64) for c in codes), "driver fault")
    require(max(abs(q - start)) <= 0.002, "unexpected pose change")


def operate(a, command, confirm):
    if command == "stop":
        issued = time.time()
        a.electronic_emergency_stop()
        print("전자 정지 요청 전송", flush=True)
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            record = a.get_arm_status()
            if record and record.timestamp > issued and int(record.msg.arm_status) == 1:
                print("전자 정지 상태 확인")
                return
            time.sleep(0.01)
        raise RuntimeError("전자 정지 응답 미확인")
    require(command in ("read", "enable-arm", "disable-arm"), "unknown command")
    initial = state(a)
    show(initial)
    if command == "read":
        return
    enabling = command == "enable-arm"
    _, start, codes, _ = initial
    if enabling:
        healthy(initial, start)
    if all(bool(c & 64) == enabling for c in codes):
        print("이미 요청 상태이다.")
        return
    require(len({bool(c & 64) for c in codes}) == 1, "mixed enable state")
    require(confirm(command), "cancelled")
    current = state(a)
    require(current[2] == codes, "driver state changed")
    if enabling:
        from arm_recovery_check import inspect
        from model import arm_names, check

        try:
            check(dict(zip(arm_names, start, strict=True)))
        except ValueError:
            inspect(start)
        healthy(current, start)
    else:
        require(
            int(current[0].motion_status) == 0
            and max(abs(current[1] - start)) <= 0.002,
            "arm moving",
        )
    try:
        if enabling and (
            int(current[0].ctrl_mode) != 1 or int(current[0].mode_feedback) != 1
        ):
            issued = time.time()
            a.set_motion_mode("j")
            deadline = time.monotonic() + 1
            while True:
                snapshot = state(a)
                healthy(snapshot, start)
                s, _, drivers, stamp = snapshot
                require(drivers == codes, "enable state changed")
                if (
                    stamp > issued
                    and int(s.ctrl_mode) == 1
                    and int(s.mode_feedback) == 1
                ):
                    break
                require(time.monotonic() < deadline, "CAN mode timeout")
                time.sleep(0.005)
        issued = time.time()
        if enabling:
            a.enable()
        else:
            a.disable()
        deadline = time.monotonic() + 2
        stable = None
        while time.monotonic() < deadline:
            snap = state(a)
            s, _, drivers, stamp = snap
            if enabling:
                healthy(snap, start)
                require(
                    int(s.ctrl_mode) == 1 and int(s.mode_feedback) == 1,
                    "CAN joint control lost",
                )
            if stamp > issued and all(bool(c & 64) == enabling for c in drivers):
                if stable is None:
                    stable = stamp
                if not enabling or stamp - stable >= 0.35:
                    show(snap)
                    return
            else:
                stable = None
            time.sleep(0.005)
        raise RuntimeError("enable/disable acknowledgement timeout")
    except BaseException:
        if enabling:
            a.electronic_emergency_stop()
        raise


def confirm(command):
    import sys

    require(sys.stdin.isatty(), "interactive terminal required")
    token = "ENABLE" if command == "enable-arm" else "DISABLE"
    warning = (
        "팔이 움직일 수 있음"
        if token == "ENABLE"
        else "지지력 해제로 팔이 내려갈 수 있음"
    )
    return input(f"{warning}. 현장 확인 후 {token} 입력: ") == token


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=["read", "enable-arm", "disable-arm", "stop"]
    )
    cmd = parser.parse_args().command
    from arm import PiperFW, detect_profile, make_arm

    with Path(__file__).with_name("arm_recovery.lock").open("a") as lock:
        if cmd in ("enable-arm", "disable-arm"):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        a = make_arm(PiperFW.V189 if cmd == "stop" else detect_profile())
        try:
            a.connect()
            if cmd != "stop":
                time.sleep(0.6)
            operate(a, cmd, confirm)
        finally:
            a.disconnect()


if __name__ == "__main__":
    main()
