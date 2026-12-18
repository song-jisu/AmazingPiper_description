from grasp import *
from pathlib import Path
import json
folder=Path('results/real_check/105550')
obs=json.loads((folder/'orange.json').read_text())['objects'][0]
cal=json.loads((folder/'candidate.json').read_text())
T=np.array(cal['T_base_cam'])
p=T[:3,:3]@np.array(obs['camera_mm'])/1000+T[:3,3]
Q0[:]=np.asarray(cal['q_rad'])
print('arm start',Q0,'target',p,flush=True)
trials=[]
for size in [.030,.026]:
 m=build(p[:2],obj=('box',[size/2]*3,0))
 for yaw in [0,.23]:
  for x in [.077,.083]:
   try:
    path=plan(m,p,yaw,27,[x,.015,.179],-12,22,22)
    s,_=trial(m,path)
   except ValueError: s=dict(passed=False,reason='IK')
   print(size,yaw,x,s,flush=True)
   trials.append(dict(simulated_size=size,assumed_yaw=yaw,offset=x,**s))
(folder/'sim_only.json').write_text(json.dumps(dict(initial_q_rad=Q0.tolist(),estimated_center_m=p.tolist(),assumed_mass_g=65,assumed_neutral_hand=True,other_objects_included=False,trials=trials),indent=2))
