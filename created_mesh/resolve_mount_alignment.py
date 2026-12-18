from pathlib import Path
import sys,json,math,xml.etree.ElementTree as E,numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'created_mesh'))
import build_adapter_ocp as c
sys.path.insert(0,str(ROOT/'AmazingPiper/scripts'))
from kinematics import quat_matrix as qmat
from audit_fastener_access import hand_holes
data=json.loads((ROOT/'created_mesh/mount_interface_measurements.json').read_text())
g=data['right_wrist']
model=E.parse(ROOT/'AmazingHand/Demo/AHSimulation/AHSimulation/AH_Right/mjcf/robot.xml').getroot()
geom=next(x for x in model.find('worldbody/body').findall('geom') if x.get('mesh')=='r_wrist_interface')
R=qmat(list(map(float,geom.get('quat').split())));t=np.array(list(map(float,geom.get('pos').split())))
hand_mounts=[]
for surf in g['cylinders']:
 if min(abs(surf['radius']-1.2),abs(surf['radius']-1.25))<1e-5 and abs(surf['location'][1]+101)<.01:
  p=R@(np.array(surf['location'])*.001)+t
  if not any(np.linalg.norm(p-np.array(v['point_in_hand']))<1e-7 for v in hand_mounts):hand_mounts.append(dict(radius_mm=surf['radius'],point_cad_mm=surf['location'],point_in_hand=p.tolist()))
target=hand_holes(c.read_step(ROOT/'created_mesh/adapter_output_access/01_Open_frame.step'))
# Wrist has three compatible clockings, separated by 120 degrees.
# Native hand +X is the palm normal. Wrist yaw is relative to the upper frame.
yaw=-math.pi/6
Ra=np.array([[math.cos(yaw),-math.sin(yaw),0],[math.sin(yaw),math.cos(yaw),0],[0,0,1]])
ta=np.array([0,0,.0488])
for h in hand_mounts:
 p=Ra@np.array(h['point_in_hand'])+ta
 dif=[np.linalg.norm(p-np.array([x/1000,y/1000,.05])) for x,y in target]
 h['point_in_adapter']=p.tolist();h['matched_adapter_xy_mm']=target[int(np.argmin(dif))];h['residual_mm']=min(dif)*1000
print('HAND TRANSFORM',Ra,ta)
print('HAND FASTENERS',json.dumps(hand_mounts,indent=2))
wrist=c.read_step(ROOT/'AmazingHand/cad/step/Amazing Hand Parts - R-Wrist_Interface.step')
from OCP.gp import gp_Trsf,gp_Ax1,gp_Pnt,gp_Dir
tt=gp_Trsf();tt.SetValues(1,0,0,-24.5,0,0,-1,-11.5,0,1,0,151)
wrist=c.transform(wrist,tt)
turn=gp_Trsf();turn.SetRotation(gp_Ax1(gp_Pnt(),gp_Dir(0,0,1)),-2*math.pi/3)
wrist=c.transform(wrist,turn)
frame=c.read_step(ROOT/'created_mesh/adapter_output_access/01_Open_frame.step')
v=c.volume(c.common(wrist,frame))
print('HAND WRIST/ADAPTER VOLUME OVERLAP MM3',v)
assert max(h['residual_mm'] for h in hand_mounts)<1e-6
assert v<1e-4
res=dict(hand_root_to_adapter=dict(xyz_m=ta.tolist(),rpy_rad=[0,0,yaw],rotation_matrix=Ra.tolist()),hand_fasteners=hand_mounts,hand_wrist_adapter_overlap_mm3=v,orientation_note='Wrist yaw is -30 deg relative to adapter_open_frame. The frame is rotated +90 deg relative to adapter_piper_flange.',palm_normal_in_hand=[1,0,0],compatible_mount_yaw_deg=[90,210,330])
(ROOT/'created_mesh/resolved_mount_alignment.json').write_text(json.dumps(res,indent=2))
