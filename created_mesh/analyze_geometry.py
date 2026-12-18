from pathlib import Path
import struct, numpy as np
from PIL import Image,ImageDraw
root=Path(__file__).parent
def load(p):
 d=p.read_bytes(); n=struct.unpack_from('<I',d,80)[0]
 a=np.frombuffer(d,dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')]),offset=84,count=n)
 return a['v'].astype(float)
for p in [root/'piper_base_cut.stl',root.parent/'piper/urdf/meshes/gripper_base.STL',root.parent/'AmazingHand/cad/stl/Amazing Hand base.stl']:
 v=load(p);print(p.name,'bounds',v.reshape(-1,3).min(0),v.reshape(-1,3).max(0))
 if p.parent==root:
  img=Image.new('RGB',(1500,650),'white');dr=ImageDraw.Draw(img)
  for i,(a,b) in enumerate([(0,1),(0,2),(1,2)]):
   dr.text((i*500+15,10),f'{"XYZ"[a]} / {"XYZ"[b]}',fill='black')
   for t in v:
    pts=[(i*500+250+x[a]*.75,330-x[b]*.75) for x in t]
    dr.polygon(pts,outline='#7e96aa')
  img.save(root/'source_mesh_views.png')
  pts=np.unique(v.reshape(-1,3),axis=0)
  for z in [0,-48.94,-334,-399,-459]:
   s=pts[abs(pts[:,2]-z)<1]
   print('z',z,'count',len(s),'radii quantile',np.quantile(np.linalg.norm(s[:,:2],axis=1),[0,.1,.25,.5,.75,.9,1]) if len(s) else None)
