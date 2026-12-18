"""Replay previously archived joint commands on the active model, without IK."""
import json
import numpy as np
from pathlib import Path
from scene import build
from grasp import trial
from model import URDF_NAME
from shape_demo import CASES
out=Path(__file__).parent/'results/recheck90'
report={'model':URDF_NAME,'cases':{}}
for name in CASES:
    old=json.loads((out/'original'/f'{name}.json').read_text())
    scene=old['validation_scene']
    if 'commands' in old:
        path=[(s['duration'],np.array(s['arm_rad']),np.array(s['hand_rad'])) for s in old['commands']]
        result,_=trial(build(scene['xy'],obj=scene['spec']),path)
    else: result='no_commands'
    print(name,result,flush=True)
    report['cases'][name]=result
(out/('replay_'+URDF_NAME+'.json')).write_text(json.dumps(report,indent=2))
