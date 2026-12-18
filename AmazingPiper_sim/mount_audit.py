"""Offline audit of URDF visual mesh sections in mm. No hardware access."""
from model import ROOT, robot, vector, origin, trimesh, np
import json
from pathlib import Path
from scipy.spatial.distance import cdist

def mesh(name,stem=None):
    for v in robot.find("link[@name='%s']"%name).findall('visual'):
        m=v.find('geometry/mesh')
        path=ROOT/m.get('filename').split('amazing_piper_description/')[1]
        if stem and stem!=path.stem: continue
        obj=trimesh.load_mesh(path)
        obj.vertices*=vector(m.get('scale'),(1,1,1))
        obj.apply_transform(origin(v))
        return obj.apply_scale(1000)

def loops(m,z):
    return [a[:,:2] for a in m.section([0,0,1],[0,0,z]).discrete]

def holes(m,z,diam,pcd):
    points=[]
    for a in loops(m,z):
        if abs(np.ptp(a,axis=0).mean()-diam)>.25: continue
        x,y,_=np.linalg.lstsq(np.c_[2*a,np.ones(len(a))],(a*a).sum(1),rcond=None)[0]
        if diam>6: x,y=(a.max(0)+a.min(0))/2
        if abs(np.hypot(x,y)*2-pcd)<.25:points.append([x,y])
    return np.array(points)

def fit(src,dst,n):
    assert len(src)==len(dst)==n
    allowed={}
    for angle in range(360):
        c,s=np.cos(np.radians(angle)),np.sin(np.radians(angle))
        dis=cdist(src@[[c,s],[-s,c]],dst)
        err=max(dis.min(0).max(),dis.min(1).max())
        if err<.08:allowed[angle]=round(float(err),5)
    return allowed

def radial(m,lo,hi):
    # Infer hole axes from cylindrical face normals in the annular wall.
    x,y,z=m.triangles_center.T
    directions=[]
    for angle in [45,135,225,315]:
        u=np.radians(angle)
        r=x*np.cos(u)+y*np.sin(u)
        t=y*np.cos(u)-x*np.sin(u)
        idx=(r>lo)&(r<hi)&(abs(t)<1.8)&(abs(z+4)<1.8)&(abs(m.face_normals@[np.cos(u),np.sin(u),0])<.003)
        normals=m.face_normals[idx]
        _,s,v=np.linalg.svd(normals,full_matrices=False)
        assert s[1]>1 and s[2]<.03
        b=np.degrees(np.arctan2(v[-1,1],v[-1,0]))
        directions.append(round(float(angle+(b-angle+90)%180-90),3))
    return directions

j,r,p,a,w=[mesh(x) for x in ['piper_link6','piper_d_receiver','adapter_piper_flange','adapter_open_frame']]+[mesh('ah_r_wrist_interface','r_wrist_interface')]
joint=robot.find("joint[@name='piper_d_receiver_mount']")
offset=origin(joint)[:2,3]*1000
rotor=fit(holes(r,-7.5,3.7,27),holes(j,-2,2.5,27)-offset,6)
frame=fit(holes(a,7,3.4,62),holes(p,5,6.25,62),4)
wrist=fit(np.vstack([holes(w,2,d,42) for d in [2.5,3.2]]),holes(a,49,3,42),9)
bore=min(loops(r,-1.1),key=lambda x:np.ptp(x[:,0]))
plug=max(loops(p,-1.1),key=lambda x:np.ptp(x[:,0]))
rad=np.linalg.norm(bore,axis=1)
data=dict(section_z_mm=-1.1,bore_radius_range_mm=[rad.min(),rad.max()],plug_x_extent_mm=[plug[:,0].min(),plug[:,0].max()],receiver_axes_deg=radial(r,23.8,26.5),plug_axes_deg=radial(p,13,18.8),yaw_to_max_error_mm=dict(receiver_on_j6=rotor,frame_on_flange=frame,wrist_on_frame=wrist))
print(data)
(Path(__file__).parent/'results/zero/mount_geometry.json').write_text(json.dumps(data,indent=2))
