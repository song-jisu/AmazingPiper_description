"""Native Amazing Hand closed chains. SI units; actuator constants are simulation assumptions."""

import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from model import ROOT

SOURCE = ROOT / "source_models/right_hand"
MOTORS = [f"finger{i}_motor{j}" for i in range(1, 5) for j in (1, 2)]
TIPS = [f"tip{i}" for i in range(1, 5)]


def attach(root, parent, placement):
    doc = ET.parse(SOURCE / "robot.xml")
    wrist = doc.find("worldbody/body")
    wrist.attrib.update(placement)
    wrist.attrib.pop("childclass", None)
    parent.append(wrist)
    # A lumped palm box approximates the wrist, shells and servo masses.
    mass = 0.4 - sum(float(a.get("mass")) for a in wrist.findall(".//body/inertial"))
    dims = np.array([0.056, 0.098, 0.105])
    diag = mass * (dims @ dims - dims * dims) / 12
    wrist.find("inertial").attrib = dict(
        mass=str(mass), pos="-.005 -.006 .054", diaginertia=" ".join(map(str, diag))
    )
    for mesh in doc.findall("asset/mesh"):
        mesh.set("file", str(ROOT / "meshes/amazing_hand" / mesh.get("file")))
        mesh.set("maxhullvert", "48")
        root.find("asset").append(mesh)
    for mat in doc.findall("asset/material"):
        root.find("asset").append(mat)
    for site in wrist.iter("site"):
        site.set("rgba", "0 0 0 0")
        site.set("size", ".0015")
    for j in wrist.iter("joint"):
        motor = j.get("name") in MOTORS
        j.attrib.update(
            damping=".006" if motor else ".00006",
            armature=".00008" if motor else ".000001",
            frictionloss=".0004" if motor else "0",
        )
    for geom in wrist.iter("geom"):
        geom.attrib.pop("class", None)
        geom.attrib.update(contype="0", conaffinity="0")
    # Contact only at exterior shells. Distinct finger bits exclude intra-finger collisions.
    for i, tip in enumerate(TIPS):
        branch = next(
            b
            for b in wrist.findall("body")
            if b.find(f".//site[@name='{tip}']") is not None
        )
        bit = 4 << i
        for geom in branch.iter("geom"):
            part = geom.get("mesh")
            if part in ("proximal_shell", "distal_shell"):
                geom.attrib.update(
                    name=f"{tip}_{part}",
                    contype=str(bit),
                    conaffinity=str(1 | (60 ^ bit)),
                    friction="1 .003 .0001",
                    condim="4",
                    solref=".004 1",
                )
    for j in doc.findall("actuator/position"):
        j.attrib.pop("class", None)
        j.attrib.update(kp="1.2", kv=".015", forcerange="-.12 .12")
        root.find("actuator").append(j)
    eq = doc.find("equality")
    for c in eq:
        c.attrib.update(solref=".002 1", solimp=".99 .999 .0005 .5 2")
    root.append(eq)
    return wrist


def neutral(m, d):
    key = ET.parse(SOURCE / "keyframes.xml").find("keyframe/key")
    q = np.fromstring(key.get("qpos"), sep=" ")
    d.qpos[6 : m.jnt_qposadr[-1]] = q
    mj.mj_normalizeQuat(m, d.qpos)
    d.ctrl[:6] = d.qpos[:6]
    d.ctrl[6:] = 0
    mj.mj_forward(m, d)


def step(m, d):
    # Compensate the arm's gravity and velocity bias only. Keep finger gravity and all contacts.
    d.qfrc_applied[:6] = d.qfrc_bias[:6]
    mj.mj_step(m, d)


def errors(m, d):
    return np.linalg.norm(d.site_xpos[m.eq_obj1id] - d.site_xpos[m.eq_obj2id], axis=1)


def tips(d):
    return np.array([d.site(t).xpos for t in TIPS])
