"""Offline comparison only. No motor commands or writing active calibration."""
import json,tomllib
import numpy as np
import cv2
from pathlib import Path
import os
os.environ.setdefault('AMAZINGPIPER_ADAPTER_DEG','0')  # Historical scan baseline
from model import cloud
from vision import transform,project
root=Path(__file__).resolve().parent
out=root/'results/zero'
f=np.load(out/'rgbd.npz')
T=np.asarray(json.loads((root/'results/real_check/105905/candidate.json').read_text())['T_base_cam'])
conf=tomllib.loads((root.parent/'AmazingHand/Demo/AHControl/config/r_hand.toml').read_text())
motors=[row[k] for row in conf['motors'] for k in ['motor1','motor2']]
readings=json.loads((out/'passive.json').read_text())['servos']
raw=np.array([readings[str(m['id'])]['median_deg'] for m in motors])
offset=np.degrees([m['offset'] for m in motors])
q=np.where([m['invert'] for m in motors],-raw,raw)-offset
z=f['z']
def compare(a):
 p,ids,links,_=cloud(f['q'][-1],np.radians(a))
 cam=transform(p[ids==7],np.linalg.inv(T))
 ok,x,y=project(cam,f['K'],z.shape)
 depth=np.full_like(z,10.)
 np.minimum.at(depth,(y,x),cam[ok,2])
 depth=cv2.erode(depth,np.ones((3,3),np.uint8))
 mask=depth<9
 err=np.abs(z-depth)
 support=np.sum(mask&(err<.016))/np.sum(mask)
 im=f['rgb'].copy()
 im[mask]=im[mask]*.5+np.array([110,90,0])
 return im[416:700,470:800],float(support)
stats={'raw_deg':raw.tolist(),'rust_example_deg':offset.tolist(),'model_input_deg':q.tolist(),'calibrated':False}
ims=[f['rgb'][416:700,470:800].copy()]
for name,a in [('neutral',np.zeros(8)),('no_offsets',raw),('rust_example',q)]:
 try:
  img,s=compare(a)
  ims.append(img)
  stats[name]=s
 except ValueError as e:stats[name]=str(e)
for im,name in zip(ims,['D435i','URDF zero','No offsets','AHControl example']):
 cv2.putText(im,name,(12,264),0,.65,(0,0,0),4,cv2.LINE_AA)
 cv2.putText(im,name,(12,264),0,.65,(255,255,255),1,cv2.LINE_AA)
cv2.imwrite(str(out/'overlay.jpg'),np.hstack(ims))
(out/'comparison.json').write_text(json.dumps(stats,indent=2))
print(stats)
