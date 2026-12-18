"""Recover the male D insert datum from the supplied Open Piper gripper."""
from pathlib import Path
import struct,json,math,sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'created_mesh'))
from measure_mount_interfaces import section
SOURCE=ROOT/'AmazingHand/cad/stl/piper_gripper.stl'
OUT=ROOT/'AmazingPiper'
def load(p):
 d=p.read_bytes();n=struct.unpack_from('<I',d,80)[0]
 return np.frombuffer(d,dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')]),offset=84,count=n)['v'].astype(float)
def save(p,t):
 p.parent.mkdir(parents=True,exist_ok=True)
 nn=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);nn/=np.maximum(np.linalg.norm(nn,axis=1)[:,None],1e-12)
 a=np.zeros(len(t),dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')]));a['n']=nn;a['v']=t
 p.write_bytes(b'AmazingPiper recovered OEM receiver; meters'.ljust(80,b' ')+struct.pack('<I',len(a))+a.tobytes())
def recover():
 tr=load(SOURCE);v,ix=np.unique(np.round(tr.reshape(-1,3),7),axis=0,return_inverse=True);ix=ix.reshape(-1,3);parent=np.arange(len(v))
 def find(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for a,b,c in ix:
  q=find(a);parent[find(b)]=q;parent[find(c)]=q
 tags=np.array([find(i) for i in ix[:,0]])
 # Source identity and the component fingerprint were measured independently.
 tri=tr[tags==20503]
 if len(tri)!=6076:raise RuntimeError('Unexpected gripper component signature')
 pts=tri.reshape(-1,3);_,rv=np.linalg.eigh((pts-pts.mean(0)).T@(pts-pts.mean(0)))
 axis=rv[:,0]
 if axis[2]<0:axis=-axis
 normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);areas=np.linalg.norm(normals,axis=1);normals/=areas[:,None]
 mask=abs(normals@axis)>.999
 flat=normals[mask]*np.sign((normals[mask]@axis))[:,None]
 axis=(flat*areas[mask,None]).sum(0);axis/=np.linalg.norm(axis)
 X=np.array([1.,0,0]);X-=axis*(X@axis);X/=np.linalg.norm(X)
 Y=np.cross(axis,X);R=np.array([X,Y,axis]).T
 vv=pts@R;centroids=tri.mean(1)@R;nn=normals@R
 mask=abs(nn[:,2])<.025
 candidates=centroids[mask,:2]-.0285*nn[mask,:2]
 keys=np.round(candidates/.0001).astype(int);unique,inv=np.unique(keys,axis=0,return_inverse=True)
 weights=np.bincount(inv,weights=areas[mask]);mode=unique[weights.argmax()]*.0001
 keep=np.linalg.norm(candidates-mode,axis=1)<.0003
 centre=np.average(candidates[keep],axis=0,weights=areas[mask][keep])
 rr=np.linalg.norm(vv[:,:2]-centre,axis=1)
 fit=vv[abs(rr-.0285)<.00015,:2]
 f=np.linalg.lstsq(np.c_[2*fit,np.ones(len(fit))],(fit*fit).sum(1),rcond=None)[0];centre=f[:2]
 zmin=vv[:,2].min();zmax=vv[:,2].max()
 bottom=(abs(nn[:,2])>.999)&(abs(centroids[:,2]-zmin)<.0001)
 top=(abs(nn[:,2])>.999)&(abs(centroids[:,2]-zmax)<.0001)
 bottom_z=np.average(centroids[bottom,2],weights=areas[bottom]);top_z=np.average(centroids[top,2],weights=areas[top])
 offset=np.r_[centre,bottom_z]
 local=tri@R-offset
 # The complete central bore provides a stronger datum than partial arcs.
 low_section=section(local*1000,.1)
 bore=min((s for s in low_section if s['rms']<.02),key=lambda s:abs(s['radius']-12.4))
 correction=np.array(bore['center'])/1000
 local[:,:,:2]-=correction
 offset[:2]+=correction
 pc=local.mean(1);distance=(pc[:,:2]*nn[:,:2]).sum(1)
 dmask=(abs(nn[:,2])<.025)&(abs(distance-.018)<.00015)&(pc[:,2]<.006)&(pc[:,2]>.0001)
 if not np.any(dmask):
  print('NO D-FLAT PATCH; candidates',sorted(zip(np.round(distance*1000,2),np.round(areas*1e6,3)),key=lambda x:-x[1])[:15])
  theta=0.
 else:
  dn=np.average(nn[dmask,:2],axis=0,weights=areas[dmask]);theta=math.atan2(dn[1],dn[0])
 C=np.array([[math.cos(theta),math.sin(theta),0],[-math.sin(theta),math.cos(theta),0],[0,0,1.]])
 local=local@C.T
 result=dict(source=str(SOURCE),source_component_id=20503,triangles=len(local),receiver_height_mm=(top_z-bottom_z)*1000,recovered_axis_in_export=axis.tolist(),export_to_receiver_rotation=(C@R.T).tolist(),export_to_receiver_translation=(-C@offset).tolist(),D_flat_rotation_rad=theta,bounds_m=[local.reshape(-1,3).min(0).tolist(),local.reshape(-1,3).max(0).tolist()],sections={})
 for z in [.1,1.,3.,6.,9.,12.4]:result['sections'][str(z)]=section(local*1000,z)
 # Rotor plate hole centres are measured from its actual URDF mesh.
 result['rotor_sections']={str(z):section(load(ROOT/'piper/urdf/meshes/link6.STL')*1000,z) for z in [-3.9,-2.,-.1]}
 save(ROOT/'created_mesh/source_gripper_insert_reference.stl',local)
 (OUT/'config').mkdir(parents=True,exist_ok=True)
 (ROOT/'created_mesh/source_gripper_insert_recovery.json').write_text(json.dumps(result,indent=2))
 print('HEIGHT',result['receiver_height_mm'],'AXIS',axis,'D ANGLE',theta)
 for z,ss in result['sections'].items():print('RECEIVER',z,[(np.round(s['center'],3).tolist(),round(s['radius'],3),round(s['rms'],4)) for s in ss])
 for z,ss in result['rotor_sections'].items():print('ROTOR',z,[(np.round(s['center'],3).tolist(),round(s['radius'],3),round(s['rms'],4)) for s in ss])
 return result
if __name__=='__main__':recover()
