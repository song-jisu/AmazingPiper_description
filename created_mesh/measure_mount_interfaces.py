from pathlib import Path
import sys,numpy as np,json,struct,math
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'created_mesh'))
import build_adapter_ocp as c
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder,GeomAbs_Plane
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE
from OCP.TopoDS import TopoDS
def surfaces(p):
 s=c.read_step(p);out=[];e=TopExp_Explorer(s,TopAbs_FACE)
 while e.More():
  f=TopoDS.Face_s(e.Current());a=BRepAdaptor_Surface(f,True)
  if a.GetType()==GeomAbs_Cylinder:
   cy=a.Cylinder();ax=cy.Axis();v=ax.Direction();q=ax.Location()
   out.append(dict(radius=cy.Radius(),axis=[v.X(),v.Y(),v.Z()],location=[q.X(),q.Y(),q.Z()],bounds=c.bounds(f)))
  e.Next()
 return dict(path=str(p),bounds=c.bounds(s),cylinders=out)
def load(p):
 d=p.read_bytes();n=struct.unpack_from('<I',d,80)[0]
 return np.frombuffer(d,dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')]),offset=84,count=n)['v'].astype(float)
def section(tri,z):
 adj={};points={}
 for t in tri:
  p=[]
  for i in range(3):
   a,b=t[i],t[(i+1)%3]
   if (a[2]<z<b[2]) or (b[2]<z<a[2]):p.append((a+(b-a)*(z-a[2])/(b[2]-a[2]))[:2])
  if len(p)!=2:continue
  ids=[tuple(np.round(x,5)) for x in p]
  for key,xy in zip(ids,p):points[key]=xy;adj.setdefault(key,set())
  adj[ids[0]].add(ids[1]);adj[ids[1]].add(ids[0])
 groups=[];left=set(adj)
 while left:
  pending=[left.pop()];seen=set(pending)
  while pending:
   for j in adj[pending.pop()]:
    if j not in seen:seen.add(j);left.discard(j);pending.append(j)
  p=np.array([points[i] for i in seen]);A=np.c_[2*p,np.ones(len(p))];f=np.linalg.lstsq(A,(p*p).sum(1),rcond=None)[0];r=np.sqrt(max(0,f[2]+sum(f[:2]**2)));err=np.sqrt(np.mean((np.linalg.norm(p-f[:2],axis=1)-r)**2))
  groups.append(dict(center=f[:2].tolist(),radius=float(r),rms=float(err),bounds=[p.min(0).tolist(),p.max(0).tolist()],n=len(p)))
 return groups
if __name__=='__main__':
 wrist=surfaces(ROOT/'AmazingHand/cad/step/Amazing Hand Parts - R-Wrist_Interface.step')
 print('RIGHT WRIST CAD',json.dumps(wrist,indent=2))
 g=load(ROOT/'piper/urdf/meshes/gripper_base.STL')*1000
 cut=load(ROOT/'created_mesh/piper_base_cut.stl')*.1
 output={'right_wrist':wrist,'piper_gripper_sections':{},'source_cut_sections':{}}
 for z in [.1,2.5,5.5,6.1,8]:
  result=section(g,z);output['piper_gripper_sections'][str(z)]=result;print('GRIPPER z',z,json.dumps(result))
  result=section(cut,z-45.9);output['source_cut_sections'][str(z-45.9)]=result;print('CUT z',z-45.9,json.dumps(result))
 (ROOT/'created_mesh/mount_interface_measurements.json').write_text(json.dumps(output,indent=2))
