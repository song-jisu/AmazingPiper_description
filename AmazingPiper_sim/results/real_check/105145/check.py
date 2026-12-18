from grasp import *
from pathlib import Path
import json
folder=Path('results/real_check/105145')
item=json.loads((folder/'orange.json').read_text())['objects'][1]
sz=np.r_[item["top_mm"],item['height_mm']]/2000
p=np.array([.43,.13,sz[2]-.015])
m=build(p[:2],obj=('box',sz.tolist(),0))
res=[]
for a in [18,22,26]:
 for x in [.070,.077,.083]:
  path=plan(m,p,0,27,[x,.015,.179],-12,a,a)
  s,_=trial(m,path)
  res.append(dict(simulated_angle=a,offset=x,**s))
(folder/'simulation_only.json').write_text(json.dumps(dict(assumed_xy=p[:2].tolist(),assumed_yaw=0,assumed_mass_g=65,trials=res),indent=2))
print([(v['simulated_angle'],v['offset'],round(v['min_hold_mm'],1)) for v in res if v['passed']])
