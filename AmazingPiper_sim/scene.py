import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from hand_dynamics import attach, neutral, step
from model import ROOT, robot, js, arm_names, origin, fk
from xml.etree.ElementTree import Element, SubElement as add, tostring

Q0 = np.radians([-24, 67, -50, 0, 6, 0])
TCP = np.array([0.095, 0, 0.15])


def vec(a):
    return " ".join(f"{x:.12g}" for x in a)


def pose(T):
    return dict(
        pos=vec(T[:3, 3]),
        quat=vec(np.roll(Rotation.from_matrix(T[:3, :3]).as_quat(), 1)),
    )


def insert_inertia(body, inertia):
    I = inertia.find("inertia")
    add(
        body,
        "inertial",
        pos=inertia.find("origin").get("xyz"),
        mass=inertia.find("mass").get("value"),
        fullinertia=" ".join(
            I.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
        ),
    )


def build(xy, probe=None, obj=None):
    root = Element("mujoco", model="AmazingPiper")
    add(root, "compiler", angle="radian", inertiafromgeom="auto")
    add(root, "option", timestep="0.0005", integrator="implicitfast")
    if obj is not None:
        root.find("option").attrib.update(cone="elliptic", impratio="10")
    vis = add(root, "visual")
    add(vis, "global", offwidth="1280", offheight="720")
    add(vis, "quality", shadowsize="2048", offsamples="4")
    add(
        vis,
        "headlight",
        ambient=".42 .42 .45",
        diffuse=".48 .48 .48",
        specular=".22 .22 .22",
    )
    assets = add(root, "asset")
    add(
        assets,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".12 .19 .28",
        rgb2=".03 .05 .09",
        width="512",
        height="512",
    )
    add(
        assets,
        "texture",
        name="grid",
        type="2d",
        builtin="checker",
        rgb1=".16 .23 .30",
        rgb2=".18 .26 .33",
        width="512",
        height="512",
    )
    add(
        assets,
        "material",
        name="bench",
        texture="grid",
        texrepeat="7 6",
        texuniform="true",
        reflectance=".06",
    )
    world = add(root, "worldbody")
    add(world, "light", pos="0 -.5 1.7", dir=".15 .22 -1", diffuse=".62 .61 .58")
    add(
        world,
        "geom",
        name="table",
        type="box",
        pos=".15 0 -.04",
        size=".86 .79 .025",
        material="bench",
    )
    add(
        world,
        "geom",
        type="cylinder",
        pos="0 0 -.0075",
        size=".084 .0075",
        rgba=".4 .48 .54 1",
    )
    actuators = add(root, "actuator")
    bodies = {"piper_base_link": add(world, "body", name="piper_base_link")}
    for k, name in enumerate(arm_names):
        j = js[name]
        key = j.find("child").get("link")
        b = add(
            bodies[j.find("parent").get("link")],
            "body",
            name=key,
            **pose(origin(j)),
        )
        bodies[key] = b
        inertia = robot.find(f"link[@name='{key}']/inertial")
        mass = float(inertia.find("mass").get("value"))
        insert_inertia(b, inertia)
        lim = j.find("limit")
        bounds = lim.get("lower") + " " + lim.get("upper")
        add(
            b,
            "joint",
            name=name,
            axis=j.find("axis").get("xyz"),
            range=bounds,
            armature=".03",
            damping="1",
        )
        add(
            actuators,
            "position",
            name=name,
            joint=name,
            kp="450",
            kv="18",
            ctrlrange=bounds,
            forcerange="-15 15",
        )
    frames = fk(np.zeros(6))
    flange = bodies["piper_link6"]
    inv = np.linalg.inv(frames["piper_link6"])
    for name in ["piper_d_receiver", "adapter_piper_flange", "adapter_open_frame"]:
        bodies[name] = add(flange, "body", name=name, **pose(inv @ frames[name]))
        insert_inertia(bodies[name], robot.find(f"link[@name='{name}']/inertial"))
    bodies["ah_r_wrist_interface"] = attach(
        root, flange, pose(inv @ frames["ah_r_wrist_interface"])
    )
    meshes = {}
    for link in robot.findall("link"):
        key = link.get("name")
        if key not in bodies:
            continue
        parent = key
        for v in link.findall("visual"):
            m = v.find("geometry/mesh")
            path = m.get("filename").split("amazing_piper_description/")[1]
            if key == "ah_r_wrist_interface" and not path.endswith(
                ("r_palm_shell.stl", "r_top_shell.stl")
            ):
                continue
            if path not in meshes:
                meshes[path] = "m" + str(len(meshes))
                add(
                    assets,
                    "mesh",
                    name=meshes[path],
                    file=str(ROOT / path),
                    scale=m.get("scale", "1 1 1"),
                    maxhullvert="40",
                )
            trans = np.linalg.inv(frames[parent]) @ frames[key] @ origin(v)
            col = (
                ".235 .29 .36 1"
                if key.startswith("piper_link") or key == "piper_base_link"
                else ".84 .88 .91 1"
            )
            if "adapter" in path or "flange" in path:
                col = ".13 .65 .65 1"
            if "servo" in path:
                col = ".21 .26 .31 1"
            add(
                bodies[parent],
                "geom",
                type="mesh",
                mesh=meshes[path],
                rgba=col,
                contype="2",
                conaffinity="1",
                **pose(trans),
            )
    add(
        bodies["piper_link6"],
        "site",
        name="approach",
        pos=vec(TCP),
        size=".005",
        rgba="0 1 .75 0",
    )
    kind, size, yaw = obj or ("box", [0.025] * 3, 0.0)
    if kind == "mesh":
        vertices = np.asarray(size, dtype=float)
        add(assets, "mesh", name="object_hull", vertex=vec(vertices.ravel()), inertia="convex")
        geometry = {"mesh": "object_hull"}
        bottom = vertices[:, 2].min()
    else:
        geometry = {"size": vec(size)}
        bottom = -size[-1]
    cube = add(
        world,
        "body",
        name="cube",
        pos=vec([*xy, -bottom - 0.011]),
        euler=vec([0, 0, yaw]),
    )
    add(cube, "freejoint")
    add(
        cube,
        "geom",
        type=kind,
        name="target",
        **geometry,
        mass=".065",
        rgba="1 .26 .045 1",
    )
    for name, pos in [
        ("A", [-0.14, -0.86, 0.73]),
        ("B", [0.98, 0.32, 0.83]),
        ("demo", [0.63, -1.20, 0.64]),
    ]:
        z = np.array(pos) - [0.18, 0, 0.19]
        z /= np.linalg.norm(z)
        x = np.cross([0, 0, 1], z)
        x /= np.linalg.norm(x)
        add(
            world,
            "camera",
            name=name,
            pos=vec(pos),
            xyaxes=vec([*x, *np.cross(z, x)]),
            fovy="43" if name != "demo" else "34",
        )
    if probe is not None:
        F = fk(Q0)["piper_link6"]
        add(
            world,
            "geom",
            name="probe",
            type="sphere",
            pos=vec(F[:3, 3] + F[:3, :3] @ probe[:3]),
            size=str(probe[3]),
            rgba="1 .32 .06 1",
            solref=".004 1",
        )
    add(
        flange,
        "camera",
        name="fingers",
        pos=".118 .34 .192",
        xyaxes=".0 .1 -1 -1 .23 .023",
        fovy="32",
    )
    xml = tostring(root, encoding="unicode")
    return mj.MjModel.from_xml_string(xml)


def init(m):
    d = mj.MjData(m)
    d.qpos[:6] = Q0
    neutral(m, d)
    for _ in range(round(0.5 / m.opt.timestep)):
        step(m, d)
    mj.mj_forward(m, d)
    return d


if __name__ == "__main__":
    import cv2

    m = build([0.43, 0.13])
    d = init(m)
    print(d.qpos, d.site("approach").xpos, d.ncon)
    with mj.Renderer(m, 480, 848) as r:
        for c in ["A", "B", "demo"]:
            r.update_scene(d, camera=c)
            cv2.imwrite("/tmp/test" + c + ".jpg", r.render()[:, :, ::-1])
