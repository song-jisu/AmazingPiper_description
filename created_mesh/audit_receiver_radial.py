from pathlib import Path
import numpy as np,json,math
from recover_piper_receiver import load
from measure_mount_interfaces import surfaces
ROOT=Path(__file__).resolve().parents[1]
t=load(ROOT/'AmazingPiper/meshes/piper/d_receiver.stl')*1000
n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-20);c=t.mean(1)
result=[]
pilot=[s for s in surfaces(ROOT/'created_mesh/adapter_output_aligned/02_Piper_flange_with_supports.step')['cylinders'] if abs(s['radius']-1.25)<1e-6 and abs(s['axis'][2])<1e-6]
assert len(pilot)==4
for a in [45,135,225,315]:
    th=math.radians(a);u=np.array([math.cos(th),math.sin(th),0]);v=np.array([-u[1],u[0],0])
    radial=c@u;tangent=c@v
    mask=(radial>23.8)&(radial<26.5)&(abs(tangent)<2.1)&(abs(c[:,2]+4)<1.8)&(abs(n@u)<.001)
    p=np.unique(np.round(t[mask].reshape(-1,3),5),axis=0);p=np.c_[p@v,p[:,2]]
    if len(p)>5:
        f=np.linalg.lstsq(np.c_[2*p,np.ones(len(p))],(p*p).sum(1),rcond=None)[0];r=math.sqrt(max(0,f[2]+f[0]**2+f[1]**2));rms=np.sqrt(np.mean((np.linalg.norm(p-f[:2],axis=1)-r)**2))
        item=dict(angle_deg=a,centre_tangent_z_mm=f[:2].tolist(),radius_mm=r,rms_mm=rms,triangles=int(mask.sum()),expected_tangent_z_mm=[0,-4],axis_error_mm=float(np.linalg.norm(f[:2]-[0,-4])))
        candidates=[s for s in pilot if abs(np.dot(s['axis'],u))>1-1e-9 and np.dot(s['location'],u)>0]
        assert len(candidates)==1,candidates
        q=np.array(candidates[0]['location']);cad=np.array([q@v,q[2]])
        item['step_pilot_axis_tangent_z_mm']=cad.tolist();item['axis_error_mm']=float(np.linalg.norm(f[:2]-cad))
        assert item['axis_error_mm']<.01 and rms<.01,item
    else:item=dict(angle_deg=a,triangles=int(mask.sum()),status='INSUFFICIENT_FACES')
    print(item);result.append(item)
assert all('axis_error_mm' in x for x in result)
(ROOT/'AmazingPiper/validation/receiver_radial_alignment.json').write_text(json.dumps(result,indent=2))
