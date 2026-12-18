import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
from AmazingPiper.scripts.kinematics import (
    HandKinematics,
    pose,
    axis_matrix,
    rpy_matrix,
    vector,
)

ROOT = Path(__file__).resolve().parents[1] / "AmazingPiper"
URDF_NAME = {"0": "AmazingPiper_adapter0.urdf", "90": "AmazingPiper.urdf"}[
    os.environ.get("AMAZINGPIPER_ADAPTER_DEG", "90")
]
robot = ET.parse(ROOT / "urdf" / URDF_NAME).getroot()
js = {j.get("name"): j for j in robot.findall("joint")}
arm_names = [f"joint{i}" for i in range(1, 7)]


def origin(e):
    o = e.find("origin")
    return (
        pose()
        if o is None
        else pose(vector(o.get("xyz")), rpy_matrix(vector(o.get("rpy"))))
    )


def check(values, tol=0):
    for k, x in values.items():
        lim = js[k].find("limit")
        if not float(lim.get("lower")) - tol <= x <= float(lim.get("upper")) + tol:
            raise ValueError(f"{k} out of range: {x}")


def fk(q, hand=None):
    h = HandKinematics(ROOT / "config/hand_kinematics.json")
    motors = h.motor_state if hand is None else dict(zip(h.motors, hand, strict=True))
    check(motors)
    values, info = h.solve(motors)
    if not info["converged"]:
        raise ValueError(info)
    arm = dict(zip(arm_names, q, strict=True))
    check(arm, 0.01)
    values.update(arm)
    return visual_tree(values)


def visual_tree(values):
    tree = {"base_link": pose()}
    todo = dict(js)
    while todo:
        size = len(todo)
        for name, j in list(todo.items()):
            parent = j.find("parent").get("link")
            if parent not in tree:
                continue
            T = tree[parent] @ origin(j)
            if j.get("type") != "fixed":
                T = T @ pose(
                    R=axis_matrix(vector(j.find("axis").get("xyz")), values[name])
                )
            tree[j.find("child").get("link")] = T
            del todo[name]
        if len(todo) == size:
            raise ValueError("Disconnected URDF")
    return tree


def cloud(q, hand=None):
    return visual_cloud(fk(q, hand))


def visual_cloud(tree):
    points = []
    ids = []
    norms = []
    for link in robot.findall("link"):
        key = link.get("name")
        for v in link.findall("visual"):
            m = v.find("geometry/mesh")
            path = ROOT / m.get("filename").split("amazing_piper_description/")[1]
            mesh = trimesh.load_mesh(path, process=False)
            mesh.vertices *= vector(m.get("scale"), (1, 1, 1))
            T = tree[key] @ origin(v)
            p, faces = trimesh.sample.sample_surface(
                mesh, max(80, int(mesh.area * 180000)), seed=len(points)
            )
            norms.append(mesh.face_normals[faces] @ T[:3, :3].T)
            points.append(p @ T[:3, :3].T + T[:3, 3])
            idx = (
                0
                if key == "piper_base_link"
                else int(key[-1])
                if key.startswith("piper_link")
                else 7
            )
            ids.extend([idx] * len(p))
    return np.vstack(points), np.array(ids), tree, np.vstack(norms)


if __name__ == "__main__":
    p, i, t, _ = cloud(np.zeros(6))
    print(len(t), np.bincount(i), t["hand_mount_frame"], p.min(0), p.max(0))
