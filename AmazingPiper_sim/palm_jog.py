"""Operator jog for the registered palm view. Default is inspection only."""

import argparse
import fcntl
import sys
import termios
import time
from pathlib import Path

import numpy as np
from arm import CHANNEL, check_can, detect_profile, make_arm, passive, target
from passive_can import PassiveCAN

from arm_recovery import check_limits, feedback, require, stationary

START = np.radians([-10.54, 15.599, -14.707, 49.201, 23.894, -85.461])
GOAL = np.radians(96.739)


def next_position(q):
    require(q.shape == (6,) and np.isfinite(q).all(), "invalid feedback")
    require(max(abs(q[:5] - START[:5])) < 0.003, "arm posture changed")
    require(START[5] - 0.002 <= q[5] <= GOAL + 0.002, "outside inspected rotation")
    remaining = np.degrees(GOAL - q[5])
    if remaining <= 0.1:
        return None
    return target(q, np.array([0.0, 0.0, 0.0, 0.0, 0.0, min(2.0, remaining)]))


def jog(a, b, q):
    require(False, "J6 jog locked after unexpected multi-axis displacement")
    dest = next_position(q)
    require(dest is not None, "already aligned")
    stationary(a, b, q, True)
    try:
        a.set_speed_percent(1)
        issued = time.time()
        a.set_motion_mode("j")
        deadline = time.monotonic() + 1.0
        while True:
            stationary(a, b, q, True)
            status = a.get_arm_status()
            if status.timestamp > issued and int(status.msg.mode_feedback) == 1:
                break
            require(time.monotonic() < deadline, "mode timeout")
            time.sleep(0.01)
        sent = time.monotonic_ns()
        a.move_j(dest.tolist())
        ready = None
        while True:
            pos, v, s, codes, stamp = feedback(a, b)
            require(
                all(codes) and int(s.ctrl_mode) == 1 and int(s.mode_feedback) == 1,
                "control lost",
            )
            require(
                max(abs(pos[:5] - START[:5])) < 0.003
                and q[5] - 0.003 <= pos[5] <= dest[5] + 0.003,
                "unexpected movement",
            )
            require(max(abs(v)) <= 0.5, "speed fault")
            require(time.monotonic_ns() - sent < 6_000_000_000, "timeout")
            if (
                stamp > sent
                and max(abs(pos - dest)) < 0.0017
                and max(abs(v)) < 0.05
                and int(s.motion_status) == 0
            ):
                if ready is None:
                    ready = stamp
                if stamp - ready > 250_000_000:
                    return pos
            else:
                ready = None
            time.sleep(0.01)
    except BaseException:
        a.electronic_emergency_stop()
        raise


def run(operator):
    require(not operator, "J6 jog locked after unexpected multi-axis displacement")
    check_can()
    q = passive()
    print("현재 각도", np.degrees(q), flush=True)
    if next_position(q) is None:
        print("목표 각도 도달. 카메라 영상으로 확인하십시오.")
        return
    a = make_arm(detect_profile())
    b = PassiveCAN(CHANNEL)
    b.start()
    try:
        a.connect()
        time.sleep(0.6)
        end = START.copy()
        end[5] = GOAL
        check_limits(a, end)
        check_limits(a, q)
        stationary(a, b, q, True)
        print("J6 목표 +96.739° · 팔 1~5축 유지 · 손 서보 명령 없음")
        if not operator:
            print("조회 전용 · 이동 없음")
            return
        require(sys.stdin.isatty(), "interactive terminal required")
        print(
            "다른 제어 중지, 작업 반경, 배선 꼬임, 비상정지 확인. 단계마다 확인하고 이상 시 중단."
        )
        print(
            "입력 대기 중 Enter만 누르면 종료. 팔 활성 상태 유지. 비상 시 하드웨어 정지 사용."
        )
        while (dest := next_position(q)) is not None:
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
            prompt = f"J6 {np.degrees(q[5]):.2f}° → {np.degrees(dest[5]):.2f}°  한 단계 이동은 + 입력 후 Enter : "
            if input(prompt).strip() != "+":
                return
            q = jog(a, b, q)
            print("실측", np.round(np.degrees(q), 3), flush=True)
        print("목표 각도 도달. 카메라로 손바닥 확인 필요.")
    finally:
        b.stop()
        a.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator", action="store_true")
    args = parser.parse_args()
    with Path(__file__).with_name("arm_recovery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.operator)
