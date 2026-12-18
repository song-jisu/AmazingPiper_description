"""Local visualization only. Sensor input over SSH, no hardware output."""

import json, struct, subprocess, sys, tempfile, threading, time
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2, numpy as np, rclpy
from PyQt5 import QtWidgets as qt, QtCore
from sensor_msgs.msg import Image, CameraInfo, JointState

sys.path.insert(0, str(Path("../AmazingPiper/scripts").resolve()))
from kinematics import (
    HandKinematics,
    pose,
    axis_matrix,
    rpy_matrix,
    matrix_rpy,
    vector,
    text,
)

root = Path("../AmazingPiper").resolve()
out = Path("results/rviz")
c = json.loads((out / "calibration.json").read_text())
T = np.array(c["T_base_cam"])
robot = ET.parse(root / "urdf/AmazingPiper.urdf")
joints = {j.get("name"): j for j in robot.findall("joint")}
arm = [f"joint{i}" for i in range(1, 7)]
hand = HandKinematics(root / "config/hand_kinematics.json")
default = hand.motor_state.copy()


def description(folder):
    mesh = Path(folder) / "meshes"
    mesh.symlink_to(root / "meshes")
    for link in robot.findall("link"):
        for color in link.findall("visual/material/color"):
            color.set(
                "rgba",
                "0.02 0.76 0.88 1"
                if link.get("name").startswith("piper")
                else "1 0.52 0.06 1",
            )
    ET.SubElement(robot.getroot(), "link", name="preview_optical")
    j = ET.SubElement(robot.getroot(), "joint", name="preview_extrinsic", type="fixed")
    ET.SubElement(j, "parent", link="base_link")
    ET.SubElement(j, "child", link="preview_optical")
    ET.SubElement(j, "origin", xyz=text(T[:3, 3]), rpy=text(matrix_rpy(T[:3, :3])))
    path = Path(folder) / "preview.urdf"
    path.write_text(
        ET.tostring(robot.getroot(), encoding="unicode").replace(
            "package://amazing_piper_description/meshes/", mesh.as_uri() + "/"
        )
    )
    return str(path)


def palm_angle(q):
    chain = []
    key = "ah_r_wrist_interface"
    while key != "base_link":
        j = next(j for j in joints.values() if j.find("child").get("link") == key)
        o = j.find("origin")
        mat = (
            pose(vector(o.get("xyz")), rpy_matrix(vector(o.get("rpy"))))
            if o is not None
            else pose()
        )
        if j.get("name") in arm:
            mat = mat @ pose(
                R=axis_matrix(
                    vector(j.find("axis").get("xyz")), q[arm.index(j.get("name"))]
                )
            )
        chain.append(mat)
        key = j.find("parent").get("link")
    W = np.linalg.multi_dot(chain[::-1])
    v = T[:3, 3] - W[:3, 3] - 0.065 * W[:3, 2]
    return np.degrees(np.arccos(np.clip(v @ W[:3, 0] / np.linalg.norm(v), -1, 1)))


def reader(pipe):
    global latest
    fmt = struct.Struct("!I16s6d")
    while True:
        header = pipe.read(fmt.size)
        if len(header) != fmt.size:
            return
        n, serial, *q = fmt.unpack(header)
        if n > 5000000 or serial.rstrip(b"\0").decode() != c["serial"]:
            return
        raw = pipe.read(n)
        if len(raw) != n:
            return
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
        if im is not None and im.shape == (720, 1280, 3):
            latest = (time.monotonic(), im, np.array(q))


app = qt.QApplication([])
rclpy.init(args=[])
node = rclpy.create_node("amazingpiper_preview")
pub = node.create_publisher(JointState, "/preview/joint_states", 1)
image = node.create_publisher(Image, "/preview/image_raw", 1)
info = node.create_publisher(CameraInfo, "/preview/camera_info", 1)
K = np.array(c["K"])
ci = CameraInfo(width=1280, height=720, distortion_model="plumb_bob", d=[0.0] * 5)
ci.k = K.ravel()
ci.r = np.eye(3).ravel()
ci.p = np.c_[K, np.zeros(3)].ravel()
snapshot = "--snapshot" in sys.argv
f = np.load(out / "snapshot.npz")
latest = (0, f["rgb"], f["q"])


class Panel(qt.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AmazingPiper · Joint preview")
        self.setGeometry(1795, 1150, 560, 850)
        self.setStyleSheet(
            "QWidget{font-size:16px;} QPushButton{padding:9px;} QLabel{padding:3px;}"
        )
        layout = qt.QVBoxLayout(self)
        layout.addWidget(qt.QLabel("<b>RViz 관절 미리보기</b>　｜　실물 제어 없음"))
        self.status = qt.QLabel()
        layout.addWidget(self.status)
        self.sliders = {}
        self.manual = False
        self.q = latest[2].copy()
        self.states, _ = hand.solve(default)
        self.warn = qt.QLabel()
        for names, title in [
            (arm, "Piper  ·  슬라이더 조작 시 가상 자세로 전환"),
            (hand.motors, "Amazing Hand  ·  영점 미보정 / 모델 기준"),
        ]:
            layout.addWidget(qt.QLabel("<b>" + title + "</b>"))
            grid = qt.QGridLayout()
            layout.addLayout(grid)
            for i, key in enumerate(names):
                limits = joints[key].find("limit")
                lo, hi = [np.degrees(float(limits.get(k))) for k in ["lower", "upper"]]
                s = qt.QSlider(QtCore.Qt.Horizontal)
                s.setRange(round(lo * 10), round(hi * 10))
                s.setPageStep(10)
                lab = qt.QLabel()
                lab.setMinimumWidth(92)
                grid.addWidget(
                    qt.QLabel(key.replace("ah_finger", "F").replace("_motor", " · M")),
                    i,
                    0,
                )
                grid.addWidget(s, i, 1)
                grid.addWidget(lab, i, 2)
                self.sliders[key] = (s, lab, lo, hi)
                s.valueChanged.connect(lambda v, k=key: self.change(k, v))
        layout.addWidget(self.warn)
        self.view = qt.QLabel()
        layout.addWidget(self.view)
        for title, fn in [
            ("J6 회전으로 손바닥을 카메라 쪽으로", self.face),
            ("팔 실측값 복귀  ·  손 모델 초기화", self.reset),
        ]:
            btn = qt.QPushButton(title)
            btn.clicked.connect(fn)
            layout.addWidget(btn)
        self.last = -1
        self.refresh()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(50)

    def refresh(self):
        outside = []
        for key, (s, l, lo, hi) in self.sliders.items():
            a = np.degrees(self.q[arm.index(key)] if key in arm else self.states[key])
            s.blockSignals(True)
            s.setRange(round(min(lo, a) * 10), round(max(hi, a) * 10))
            s.setValue(round(a * 10))
            s.blockSignals(False)
            l.setText(f"{a:.3f}°")
            bad = a < lo - 1e-4 or a > hi + 1e-4
            l.setStyleSheet("color:#dc6620" if bad else "")
            if bad:
                outside.append(key)
        self.warn.setText(
            "URDF 범위 밖  ·  " + ", ".join(outside)
            if outside
            else "시각화 전용  ·  충돌 검사 없음"
        )
        self.view.setText(
            f"손바닥 법선과 카메라 방향 사이 각도   {palm_angle(self.q):.1f}°"
        )

    def change(self, key, v):
        self.manual = True
        if key in arm:
            self.q[arm.index(key)] = np.radians(v / 10)
        else:
            self.states, result = hand.solve({key: np.radians(v / 10)})
            if not result["converged"]:
                self.refresh()
                self.warn.setText("손 링크 제약 미충족  ·  직전 자세 유지")
                return
        self.refresh()

    def face(self):
        self.manual = True
        self.q[5] = min(
            np.radians(np.linspace(-120, 120, 481)),
            key=lambda a: palm_angle([*self.q[:5], a]),
        )
        self.refresh()

    def reset(self):
        self.manual = False
        self.q = latest[2].copy()
        hand.__init__(root / "config/hand_kinematics.json")
        self.states, _ = hand.solve(default)
        self.refresh()

    def tick(self):
        if any(p.poll() is not None for p in procs[:2]):
            app.quit()
            return
        t, im, q = latest
        if not self.manual and not np.array_equal(self.q, q):
            self.q = q.copy()
            self.refresh()
        src = (
            "저장 영상"
            if snapshot
            else "실시간 RGB"
            if time.monotonic() - t < 1
            else "영상 중단 · 마지막 프레임"
        )
        self.status.setText(
            src + "　｜　" + ("가상 자세" if self.manual else "팔 실측 자세")
        )
        msg = JointState()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.name = arm + list(self.states)
        msg.position = [*self.q, *self.states.values()]
        pub.publish(msg)
        if t != self.last or time.monotonic() - self.sent > 0.4:
            self.last = t
            self.sent = time.monotonic()
            frame = Image(height=720, width=1280, encoding="bgr8", step=3840)
            frame.header.stamp = msg.header.stamp
            frame.header.frame_id = "preview_optical"
            frame.data.frombytes(im.tobytes())
            ci.header = frame.header
            info.publish(ci)
            image.publish(frame)
        rclpy.spin_once(node, timeout_sec=0)


procs = []
with tempfile.TemporaryDirectory() as folder:
    try:
        procs.append(
            subprocess.Popen(
                [
                    "/opt/ros/jazzy/lib/robot_state_publisher/robot_state_publisher",
                    description(folder),
                    "--ros-args",
                    "-r",
                    "joint_states:=/preview/joint_states",
                    "-r",
                    "robot_description:=/preview/robot_description",
                ]
            )
        )
        procs.append(
            subprocess.Popen(
                ["rviz2", "-d", str(Path("rviz_preview/preview.rviz").resolve())]
            )
        )
        if not snapshot:
            p = subprocess.Popen(
                [
                    "ssh",
                    "-T",
                    "-o",
                    "BatchMode=yes",
                    "Thor-jisu",
                    "cd AmazingPiper_ws && .venv/bin/python -",
                ],
                stdin=open("rviz_preview/stream.py"),
                stdout=subprocess.PIPE,
            )
            procs.append(p)
            threading.Thread(target=reader, args=(p.stdout,), daemon=True).start()
        w = Panel()
        w.show()
        app.exec_()
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(3)
            except subprocess.TimeoutExpired:
                p.kill()
        rclpy.try_shutdown()
