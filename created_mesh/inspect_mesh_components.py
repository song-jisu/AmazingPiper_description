from pathlib import Path
import numpy as np,struct,json
ROOT=Path(__file__).resolve().parent.parent
def analyze(p):
 d=p.read_bytes();n=struct.unpack_from('<I',d,80)[0]
 a=np.frombuffer(d,dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')]),offset=84,count=n)
 tr=a['v'].astype(float);v,ix=np.unique(np.round(tr.reshape(-1,3),7),axis=0,return_inverse=True);ix=ix.reshape(-1,3)
 parents=np.arange(len(v))
 def find(i):
  while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
  return i
 for t in ix:
  x=find(t[0]);parents[find(t[1])]=x;parents[find(t[2])]=x
 tags=np.array([find(i) for i in ix[:,0]]);keys,counts=np.unique(tags,return_counts=True)
 results=[]
 for k in keys[np.argsort(-counts)]:
  ids=np.flatnonzero(tags==k);ps=tr[ids].reshape(-1,3);cent=ps.mean(0);q=ps-cent;ev,R=np.linalg.eigh(q.T@q);proj=q@R
  results.append(dict(id=int(k),triangles=len(ids),bounds=[ps.min(0).tolist(),ps.max(0).tolist()],pca_size=(proj.max(0)-proj.min(0)).tolist(),pca_rotation=R.tolist(),pca_centre=cent.tolist()))
 print(p.name,'triangle count',n,'components',len(keys));print(json.dumps(results,indent=2))
 return dict(path=str(p),triangles=n,components=len(keys),largest=results)
if __name__=='__main__':
 out=[]
 for p in [ROOT/'AmazingHand/cad/stl/piper_gripper.stl',ROOT/'piper/urdf/meshes/gripper_base.STL']:
  out.append(analyze(p))
 (ROOT/'created_mesh/piper_mesh_components.json').write_text(json.dumps(out,indent=2))
