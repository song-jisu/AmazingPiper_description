from pathlib import Path
import xml.etree.ElementTree as E,json,struct,sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'created_mesh'))
import build_adapter_ocp as c
from audit_fastener_access import hand_holes
def load(p):
 d=p.read_bytes();n=struct.unpack_from('<I',d,80)[0]
 return np.frombuffer(d,dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')]),offset=84,count=n)['v'].astype(float)
def qmat(q):
 w,x,y,z=np.array(q)/np.linalg.norm(q)
 return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
P=ROOT/'AmazingHand/Demo/AHSimulation/AHSimulation/AH_Right/mjcf'
root=E.parse(P/'robot.xml').getroot();wr=root.find('worldbody/body')
summary=[]
def body(b,parent):
 summary.append(dict(name=b.get('name'),parent=parent,pos=b.get('pos'),quat=b.get('quat'),joints=[x.attrib for x in b.findall('joint')],geoms=len(b.findall('geom')),inertial=b.find('inertial').attrib if b.find('inertial') is not None else None))
 for sub in b.findall('body'):body(sub,b.get('name'))
body(wr,None)
print('BODIES',json.dumps(summary,indent=2))
print('ACTUATORS',[x.attrib for x in root.find('actuator')])
for name in ['r_wrist_interface','r_hand_plate','scs0009']:
 v=load(P/'assets'/(name+'.stl')).reshape(-1,3)
 g=wr.find("geom[@mesh='"+name+"']")
 R=qmat(list(map(float,g.get('quat','1 0 0 0').split())));T=np.array(list(map(float,g.get('pos','0 0 0').split())))
 world=v@R.T+T
 print(name,'local bounds',v.min(0),v.max(0),'hand root bounds',world.min(0),world.max(0),'transform',g.attrib)
print('HAND ADAPTER HOLES',hand_holes(c.read_step(ROOT/'created_mesh/adapter_output_access/01_Open_frame.step')))
for name in ['link6.STL','gripper_base.STL']:
 v=load(ROOT/'piper/urdf/meshes'/name).reshape(-1,3)
 print('PIPER',name,'bounds',v.min(0),v.max(0))
(ROOT/'created_mesh/hand_mjcf_structure.json').write_text(json.dumps(summary,indent=2))
