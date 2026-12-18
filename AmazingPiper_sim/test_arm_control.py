import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from arm_control import operate


class Fake:
    def __init__(self):
        self.code = 0
        self.mode = 0
        self.calls = []
        self.q = np.radians([0.405, -2.18, 1.317, -6.639, 25.77, -43.778])
        self.drift = False

    def get_arm_status(self):
        return NS(
            timestamp=time.time(),
            msg=NS(
                ctrl_mode=self.mode,
                mode_feedback=self.mode,
                arm_status=int("stop" in self.calls),
                motion_status=0,
                teach_status=0,
                err_code=0,
            ),
        )

    def get_joint_angles(self):
        return NS(timestamp=time.time(), msg=self.q)

    def get_driver_states(self, i):
        return NS(timestamp=time.time(), msg=NS(foc_status_code=self.code))

    def set_motion_mode(self, m):
        self.calls.append(m)
        self.mode = 1

    def enable(self):
        self.calls.append("enable")
        self.code = 64
        if self.drift:
            self.q[0] += 0.02

    def disable(self):
        self.calls.append("disable")
        self.code = 0

    def electronic_emergency_stop(self):
        self.calls.append("stop")


class TestPower(unittest.TestCase):
    def setUp(self):
        self.a = Fake()
        p = patch("builtins.print")
        p.start()
        self.addCleanup(p.stop)

    def test_read_and_cancel(self):
        operate(self.a, "read", bool)
        with self.assertRaises(RuntimeError):
            operate(self.a, "enable-arm", lambda _: False)
        self.assertFalse(self.a.calls)

    def test_power(self):
        operate(self.a, "enable-arm", bool)
        operate(self.a, "enable-arm", bool)
        operate(self.a, "disable-arm", bool)
        self.assertEqual(self.a.calls, ["j", "enable", "disable"])

    def test_fault(self):
        self.a.code = 1
        with self.assertRaises(RuntimeError):
            operate(self.a, "enable-arm", bool)
        self.assertFalse(self.a.calls)

    def test_drift(self):
        self.a.drift = True
        with self.assertRaises(RuntimeError):
            operate(self.a, "enable-arm", bool)
        self.assertEqual(self.a.calls, ["j", "enable", "stop"])

    def test_stop(self):
        operate(self.a, "stop", bool)
        self.assertEqual(self.a.calls, ["stop"])
