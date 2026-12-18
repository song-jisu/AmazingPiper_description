"""Offline check. Requires manifold3d for the mesh intersection tests."""
import os
assert os.environ.get('AMAZINGPIPER_ADAPTER_DEG','90')=='90'
from model import ROOT, ET, robot, fk, js, origin, trimesh, np
import json
from pathlib import Path
import mujoco as mj
from scene import build

out=Path(__file__).resolve().parent/'results/zero'
for suffix in ['.urdf','.portable.urdf','_control.urdf']:
    original,variant=[ET.parse(ROOT/'urdf'/('AmazingPiper'+tag+suffix)).getroot() for tag in ('_adapter0','')]
    original.find("joint[@name='adapter_frame_fixed']/origin").set('rpy','0 0 1.5707963267948966')
    assert ET.tostring(original)==ET.tostring(variant)
    for m in variant.iter('mesh'):
        path=m.get('filename').replace('package://amazing_piper_description/','../')
        assert (ROOT/'urdf'/path).is_file(),path
q=np.load(out/'rgbd.npz')['q'][-1]
tree=fk(q)
m=build([.43,.13])
d=mj.MjData(m)
d.qpos[:6]=q
mj.mj_forward(m,d)
for name in ['piper_link6','adapter_piper_flange','adapter_open_frame','ah_r_wrist_interface']:
    np.testing.assert_allclose(d.body(name.removeprefix('ah_')).xmat.reshape(3,3),tree[name][:3,:3],atol=1e-6)
    np.testing.assert_allclose(d.body(name.removeprefix('ah_')).xpos,tree[name][:3,3],atol=1e-6)
base=ET.parse(ROOT/'urdf/AmazingPiper_adapter0.urdf')
js['adapter_frame_fixed']=base.find("joint[@name='adapter_frame_fixed']")
ref=fk(q)
js['adapter_frame_fixed']=robot.find("joint[@name='adapter_frame_fixed']")
for name in ['piper_link6','piper_d_receiver','adapter_piper_flange']:
    np.testing.assert_allclose(tree[name],ref[name])
w='ah_r_wrist_interface'
delta=np.linalg.inv(tree['adapter_piper_flange'])@tree[w]@np.linalg.inv(ref[w])@tree['adapter_piper_flange']
np.testing.assert_allclose(delta,[[0,-1,0,0],[1,0,0,0],[0,0,1,0],[0,0,0,1]],atol=1e-9)
a,b=[trimesh.load_mesh(ROOT/'meshes/adapter'/p) for p in ('open_frame.stl','piper_flange.stl')]
a.apply_transform(origin(js['adapter_frame_fixed']))
board=trimesh.creation.box([48,12,15]);board.apply_translation([0,0,29.5])
overlap={k:float(trimesh.boolean.intersection([a,x]).volume) for k,x in [('flange',b),('board_envelope',board)]}
assert max(overlap.values())<1e-5
report=dict(joint='adapter_frame_fixed',yaw_change_deg=90,q_deg=np.degrees(q).tolist(),wrist_position_change_mm=float(np.linalg.norm(tree[w][:3,3]-ref[w][:3,3])*1000),frame_overlap_mm3=overlap,mujoco_fk='pass')
print(report)
(out/'adapter90_check.json').write_text(json.dumps(report,indent=2))
