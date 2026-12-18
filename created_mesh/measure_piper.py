from analyze_geometry import load,root
import numpy as np,json
from PIL import Image,ImageDraw
tri=load(root/'piper_base_cut.stl')*.1
def section(tri,z):
 seg=[]
 for t in tri:
  p=[]
  for i in range(3):
   a,b=t[i],t[(i+1)%3]
   if (a[2]<z<b[2]) or (b[2]<z<a[2]):
    p.append((a+(b-a)*(z-a[2])/(b[2]-a[2]))[:2])
  if len(p)==2 and np.linalg.norm(p[0]-p[1])>1e-7:seg.append(p)
 # connected components of intersection segments using rounded coordinates
 nodes={};adj={};xy=[]
 for s in seg:
  ids=[]
  for p in s:
   key=tuple(np.round(p,4)); idx=nodes.get(key)
   if idx is None:idx=len(xy);nodes[key]=idx;xy.append(p);adj[idx]=set()
   ids.append(idx)
  a,b=ids;adj[a].add(b);adj[b].add(a)
 groups=[];remaining=set(adj)
 while remaining:
  pending=[remaining.pop()];group=set(pending)
  while pending:
   for j in adj[pending.pop()]:
    if j not in group:group.add(j);remaining.discard(j);pending.append(j)
  groups.append(np.array([xy[j] for j in group]))
 return groups,seg
report={}
im=Image.new('RGB',(1800,900),'white');dr=ImageDraw.Draw(im)
for k,z in enumerate([-0.1,-3,-20,-34,-37,-39.5,-40.5,-44]):
 groups,seg=section(tri,z); out=[]
 ox=(k%4)*450+225;oy=(k//4)*450+225
 for s in seg:dr.line([(ox+p[0]*6,oy-p[1]*6) for p in s],fill='#274b66',width=2)
 dr.text((ox-210,oy-210),f'STL/10 section z={z} mm',fill='black')
 for p in groups:
  A=np.c_[2*p,np.ones(len(p))];B=(p*p).sum(1);f=np.linalg.lstsq(A,B,rcond=None)[0]
  r=np.sqrt(max(0,f[2]+sum(f[:2]**2)));err=np.sqrt(np.mean((np.linalg.norm(p-f[:2],axis=1)-r)**2))
  out.append(dict(n=len(p),center=f[:2].tolist(),radius=r,rms=err,bounds=[p.min(0).tolist(),p.max(0).tolist()]))
 print('SECTION',z,json.dumps(out))
 report[str(z)]=out
im.save(root/'piper_sections.png')
(root/'piper_measurements.json').write_text(json.dumps(report,indent=2))
v=load(root.parent/'piper/urdf/meshes/link6.STL')*1000
print('LINK6 BOUNDS',v.reshape(-1,3).min(0),v.reshape(-1,3).max(0))
