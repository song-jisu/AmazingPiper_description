from pathlib import Path
import sys,json,math,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'created_mesh'))
from recover_piper_receiver import load,save
from measure_mount_interfaces import section
OUT=ROOT/'AmazingPiper'
def extract_component(tri,wanted):
 v,ix=np.unique(np.round(tri.reshape(-1,3),7),axis=0,return_inverse=True);ix=ix.reshape(-1,3);parent=np.arange(len(v))
 def find(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for a,b,c in ix:
  q=find(a);parent[find(b)]=q;parent[find(c)]=q
 tags=np.array([find(i) for i in ix[:,0]])
 return tri[tags==wanted]
def prepare():
 info=json.loads((ROOT/'created_mesh/source_gripper_insert_recovery.json').read_text())
 R=np.array(info['export_to_receiver_rotation']);t=np.array(info['export_to_receiver_translation']);t[2]-=.006
 raw=load(ROOT/'created_mesh/open_piper600_d435_part05_arm.stl')
 tri=extract_component(raw,35571)
 if len(tri)!=3396:raise RuntimeError('Receiver component fingerprint changed')
 tri=tri@R.T+t
 # Arm and detached gripper STL exports have independent tool yaw. Normalize
 # the actual receiver's four radial axes to the adapter's 45-degree pattern.
 nn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);nn/=np.maximum(np.linalg.norm(nn,axis=1)[:,None],1e-20)
 cc=tri.mean(1);guess=math.radians(1.862);u=np.array([math.cos(guess),math.sin(guess),0]);v=np.array([-u[1],u[0],0])
 radial=(cc@u>.0238)&(cc@u<.0265)&(abs(cc@v)<.0021)&(abs(cc[:,2]+.004)<.0018)&(abs(nn@u)<.001)
 if radial.sum()<30:raise RuntimeError('Cannot recover receiver radial screw axis')
 _,_,vh=np.linalg.svd(nn[radial]);ax=vh[-1]
 if ax@u<0:ax=-ax
 screw_angle=math.atan2(ax[1],ax[0]);adjust=math.pi/4-screw_angle
 rotate=np.array([[math.cos(adjust),-math.sin(adjust),0],[math.sin(adjust),math.cos(adjust),0],[0,0,1]])
 tri=tri@rotate.T
 normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);areas=np.linalg.norm(normals,axis=1);normals/=areas[:,None]
 cc=tri.mean(1);vv=tri.reshape(-1,3)
 z0=vv[:,2].min();z1=vv[:,2].max()
 bottom=(abs(normals[:,2])>.999)&(abs(cc[:,2]-z0)<.0001)
 top=(abs(normals[:,2])>.999)&(abs(cc[:,2]-z1)<.0001)
 bottom_z=np.average(cc[bottom,2],weights=areas[bottom]);top_z=np.average(cc[top,2],weights=areas[top])
 sections={str(z):section(tri*1000,z) for z in [bottom_z*1000+.1,-6.1,-3.5,-.1]}
 for z,ss in sections.items():print('NEW RECEIVER',z,[(np.round(s['center'],4).tolist(),round(s['radius'],4),round(s['rms'],5)) for s in ss])
 base_section=sections[str(bottom_z*1000+.1)]
 rec=[s for s in base_section if 1.1<s['radius']<1.9 and s['rms']<.025 and 12.8<np.linalg.norm(s['center'])<14.2]
 rotor=section(load(ROOT/'piper/urdf/meshes/link6.STL')*1000,-.1)
 target=[s for s in rotor if 1.1<s['radius']<1.4 and s['rms']<.01 and 12.8<np.linalg.norm(s['center'])<14.2]
 if len(rec)!=6 or len(target)!=6:raise RuntimeError('Six-hole rotor/receiver pattern not found: '+str((len(rec),len(target))))
 p=np.array([s['center'] for s in rec]);q=np.array([s['center'] for s in target]);cp=p.mean(0);cq=q.mean(0)
 candidates=[]
 for a in p-cp:
  for b in q-cq:
   angle=math.atan2(b[1],b[0])-math.atan2(a[1],a[0]);angle=math.atan2(math.sin(angle),math.cos(angle))
   M=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
   moved=(p-cp)@M.T+cq;dist=np.linalg.norm(moved[:,None,:]-q[None,:,:],axis=2);err=np.min(dist,axis=1)
   candidates.append((float(np.max(err)),abs(angle),angle,M,err,moved))
 candidates.sort(key=lambda a:(round(a[0],3),a[1]))
 err,_,angle,M,resid,moved=candidates[0]
 if err>.08:raise RuntimeError('Receiver bolt fit exceeds .08 mm '+str(err))
 xy=(cq-M@cp)/1000
 # Sixfold mounting symmetry; choose the equivalent yaw nearest zero.
 pose=np.eye(4);pose[:2,:2]=M;pose[:2,3]=xy;pose[2,3]=-bottom_z
 save(OUT/'meshes/piper/d_receiver.stl',tri)
 report=dict(source_repository='https://github.com/agilexrobotics/open_piper_description',source_commit='1b9077c4fca0141783dfdd621242eb4a0efcb6aa',source_gripper='meshes/stl_exports/open_piper600_d435/part_12_gripper.stl',source_arm='meshes/stl_exports/open_piper600_d435/part_05_arm.stl',receiver_component_triangles=len(tri),receiver_height_mm=(top_z-bottom_z)*1000,receiver_top_relative_adapter_mm=top_z*1000,receiver_bottom_relative_adapter_mm=bottom_z*1000,piper_link6_to_receiver_pose=pose.tolist(),xyz_m=pose[:3,3].tolist(),rpy_rad=[0,0,angle],six_rotor_hole_centres_mm=q.tolist(),six_receiver_hole_centres_before_transform_mm=p.tolist(),six_receiver_hole_centres_after_transform_mm=moved.tolist(),bolt_pattern_max_error_mm=err,bolt_pattern_residuals_mm=resid.tolist(),sections=sections,datum_note='Recovered D-receiver belongs to the arm mesh. Gripper D-insert datum was used to place it; six-hole pattern matched to the supplied rotor plate, choosing smallest equivalent yaw. This is CAD geometric alignment, not robot calibration.')
 (OUT/'config/piper_mount_alignment.json').write_text(json.dumps(report,indent=2))
 report['receiver_yaw_normalization_rad']=adjust
 report['receiver_original_radial_axis_angle_rad']=screw_angle
 report['radial_axis_z_mm']=-4.
 (OUT/'config/piper_mount_alignment.json').write_text(json.dumps(report,indent=2))
 print('MOUNT',pose,'ERROR MM',err,'HEIGHT MM',(top_z-bottom_z)*1000)
 return report
if __name__=='__main__':prepare()
