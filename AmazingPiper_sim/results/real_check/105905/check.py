"""Estimate obstacle clearance in a surrogate scene. Does not connect to hardware."""
from grasp import *
from pathlib import Path
from unittest.mock import patch
import json,scene,xml.etree.ElementTree as ET
folder=Path('results/real_check/105905')
obj=json.loads((folder/'diagnostic.json').read_text())['objects'][1]
cal=json.loads((folder/'candidate.json').read_text())
T=np.array(cal['T_base_cam'])
K=np.array(cal['K'])
Q0[:]=np.array(cal['q_rad'])
def back(x,y):
 r=T[:3,:3]@np.linalg.inv(K)@[x,y+262,1]
 return (T[:3,3]+r*(.015-T[2,3])/r[2])[:2]
blocks=[back(x,y) for x,y in [(839,216),(885,254),(937,261),(985,334)]]
def xml(root,**kw):
 for i,xy in enumerate(blocks):
  ET.SubElement(root.find('worldbody'),'geom',name=f'block{i}',type='box',size='.018 .018 .015',pos=scene.vec([*xy,0]))
 return ET.tostring(root,**kw)
p=np.r_[obj['xy_m'],0.]
yaw=np.radians(obj['yaw_deg']+90)
trials=[]
for sz in [.029,.032]:
 with patch.object(scene,'tostring',xml):
  m=build(p[:2],obj=('box',[sz/2,sz/2,.015],yaw))
 for x in [.077,.083]:
  for a in [18,22]:
   try:
    path=plan(m,p,yaw,27,[x,.015,.179],-12,a,a)
    s,_=trial(m,path)
   except ValueError: s=dict(passed=False,reason='IK')
   print(sz,x,a,s,flush=True)
   trials.append(dict(simulated_width=sz,offset=x,angle=a,**s))
(folder/'sim_only.json').write_text(json.dumps(dict(initial_q_rad=Q0.tolist(),estimated_center_m=p.tolist(),blocks=np.asarray(blocks).tolist(),assumed_mass_g=65,assumed_neutral_hand=True,motion_allowed=False,trials=trials),indent=2))
