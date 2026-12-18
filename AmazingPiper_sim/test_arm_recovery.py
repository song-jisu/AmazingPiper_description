"""No devices. Historical replay and simulated SDK failure injection."""

import json
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

import arm_recovery as rec

Q = np.radians([0.405, -2.18, 1.317, -6.639, 25.77, -43.778])


def silent(*args, **kw):
    pass


class Fake:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.joint = enabled
        self.calls = []
        self.q = Q.copy()
        self.fault = None

    def get_joint_angle_vel_limits(self, i, **kwargs):
        return NS(msg=NS(min_angle_limit=-3.0, max_angle_limit=3.0))

    def get_joint_acc_limits(self, i, **kwargs):
        return NS(msg=NS(max_joint_acc=2.0))

    def get_arm_status(self):
        return NS(timestamp=time.time())

    def get_driver_states(self, i):
        return NS(timestamp=time.time())

    def set_speed_percent(self, n):
        self.calls.append(("speed", n))

    def set_motion_mode(self, m):
        self.calls.append(("mode", m))
        self.joint = True

    def enable(self):
        self.calls.append("enable")
        self.enabled = True
        if self.fault == "drift":
            self.q[5] += 0.005

    def move_j(self, dest):
        self.calls.append("move")
        np.testing.assert_allclose(dest, rec.plan(Q))
        self.q = np.array(dest)

    def electronic_emergency_stop(self):
        self.calls.append("stop")


def fake_read(arm, bus):
    if "move" in arm.calls and arm.fault == "lost":
        raise RuntimeError("feedback lost")
    s = NS(ctrl_mode=int(arm.joint), mode_feedback=int(arm.joint), motion_status=0)
    return (
        arm.q.copy(),
        np.zeros(6),
        s,
        [64 if arm.enabled else 0] * 6,
        time.monotonic_ns(),
    )


class Tests(unittest.TestCase):
    def test_history(self):
        path = Path(__file__).parent / "results/zero/session/replay/records.json"
        runs = json.loads(path.read_text())
        self.assertEqual(len(runs), 3)
        for name, rows in runs.items():
            q = np.array(rows[0][1])
            target = rec.plan(q)
            for row in rows[1:]:
                np.testing.assert_allclose(target, row[3], atol=1e-9)
                self.assertEqual(row[4], 1)
            # No motion_status in recordings. Test position/velocity only.
            samples = (
                (r[0] - rows[0][0], np.array(r[1]), np.array(r[2]), True)
                for r in rows[1:]
            )
            if "show100-vibration" in name:
                with self.assertRaisesRegex(RuntimeError, "no settled"):
                    rec.monitor(q, target, samples, silent)
            else:
                final = rec.monitor(q, target, samples, silent)
                self.assertLessEqual(max(abs(final - target)), 0.002)

    def test_wrong_start(self):
        for i, x in [(1, -0.06), (2, 0.06), (5, 3.0), (1, np.nan), (1, 0.0)]:
            q = Q.copy()
            q[i] = x
            with self.assertRaises(ValueError):
                rec.plan(q)

    def test_monitor_faults(self):
        for elapsed, pos, velocity in [
            (20, Q, 0),
            (0.3, Q, 0),
            (0.01, Q + 0.02, 0),
            (0.01, Q, 3),
            (0.01, Q, np.nan),
        ]:
            with self.assertRaises(RuntimeError):
                rec.monitor(
                    Q,
                    rec.plan(Q),
                    [
                        (0.005, Q, np.zeros(6), True),
                        (elapsed, pos, np.full(6, velocity), True),
                    ],
                    silent,
                )

    @patch.object(rec, "feedback", fake_read)
    def test_sdk_sequence(self):
        for activate in (False, True):
            arm = Fake(not activate)
            rec.execute(arm, None, Q, rec.plan(Q), activate, silent)
            self.assertEqual(
                arm.calls,
                [("speed", 1), ("mode", "j")]
                + (["enable"] if activate else [])
                + ["move"],
            )

    @patch.object(rec, "feedback", fake_read)
    def test_stop(self):
        for fault in ("drift", "lost"):
            arm = Fake()
            arm.fault = fault
            with self.assertRaises(RuntimeError):
                rec.execute(arm, None, Q, rec.plan(Q), True, silent)
            self.assertEqual(arm.calls[-1], "stop")
            self.assertEqual("move" in arm.calls, fault == "lost")

    @patch.object(rec, "feedback", fake_read)
    def test_wrong_enable_or_target(self):
        arm = Fake()
        for dest, activation in [(rec.plan(Q), False), (Q, True)]:
            with self.assertRaises(RuntimeError):
                rec.execute(arm, None, Q, dest, activation, silent)
        self.assertFalse(arm.calls)


if __name__ == "__main__":
    unittest.main()
