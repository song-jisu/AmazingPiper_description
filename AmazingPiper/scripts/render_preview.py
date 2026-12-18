#!/usr/bin/env python3
from pathlib import Path
import sys,math,struct,xml.etree.ElementTree as ET
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from kinematics import HandKinematics,pose,rpy_matrix,vector
from validate_model import urdf_fk
PKG=Path(__file__).resolve().parents[1]

def mesh(path):
    b=path.read_bytes();n=struct.unpack_from('<I',b,80)[0]
    assert 84+n*50==len(b),path
    return np.frombuffer(b,dtype=np.dtype([('normal','<f4',(3,)),('v','<f4',(3,3)),('attr','<u2')]),offset=84,count=n)['v'].astype(float)

def render(items,path,title,cam=(1.3,-2,1.1),w=1400,h=1200):
    c=np.array(cam,dtype=float);c/=np.linalg.norm(c);right=np.cross([0,0,1],c);right/=np.linalg.norm(right);up=np.cross(c,right);R=np.array([right,up,c]).T
    triangles=[];colours=[]
    light=np.array([.1,-.5,1]);light/=np.linalg.norm(light)
    for t,colour in items:
        n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-20)
        shade=.58+.42*np.abs(n@light)
        triangles.append(t@R);colours.append(np.clip(np.array(colour)[:3]*255*shade[:,None],0,255).astype(np.uint8))
    t=np.concatenate(triangles);colours=np.concatenate(colours);p=t.reshape(-1,3);lo=p.min(0);hi=p.max(0);mid=(hi+lo)/2;scale=min((w-130)/(hi[0]-lo[0]),(h-180)/(hi[1]-lo[1]));t=(t-mid)*scale
    t[:,:,0]+=w/2;t[:,:,1]=h/2+55-t[:,:,1]
    canvas=np.full((h,w,3),[244,246,249],dtype=np.uint8);depth=np.full((h,w),-np.inf)
    for q,colour in zip(t,colours):
        x,y,z=q.T;x0=max(0,int(x.min()));x1=min(w-1,int(math.ceil(x.max())));y0=max(0,int(y.min()));y1=min(h-1,int(math.ceil(y.max())))
        den=(y[1]-y[2])*(x[0]-x[2])+(x[2]-x[1])*(y[0]-y[2])
        if abs(den)<1e-10 or x1<x0 or y1<y0:continue
        yy,xx=np.mgrid[y0:y1+1,x0:x1+1];xx=xx+.5;yy=yy+.5
        a=((y[1]-y[2])*(xx-x[2])+(x[2]-x[1])*(yy-y[2]))/den;b=((y[2]-y[0])*(xx-x[2])+(x[0]-x[2])*(yy-y[2]))/den;cc=1-a-b
        zz=a*z[0]+b*z[1]+cc*z[2];sub=depth[y0:y1+1,x0:x1+1];mask=(a>=-1e-8)&(b>=-1e-8)&(cc>=-1e-8)&(zz>sub);sub[mask]=zz[mask];canvas[y0:y1+1,x0:x1+1][mask]=colour
    image=Image.fromarray(canvas);d=ImageDraw.Draw(image);f='C:/Windows/Fonts/arial.ttf';d.text((45,27),title,font=ImageFont.truetype(f,35),fill='#25384b');image.save(path);print('SAVED',path,flush=True)

def main():
    root=ET.parse(PKG/'urdf/AmazingPiper.urdf').getroot();hand=HandKinematics(PKG/'config/hand_kinematics.json');states,_=hand.solve({});frames=urdf_fk(root,states);items=[];close=[];receiver=[]
    inverse=np.linalg.inv(frames['adapter_open_frame'])
    for link in root.findall('link'):
        name=link.get('name')
        for v in link.findall('visual'):
            m=v.find('geometry/mesh')
            if m is None:continue
            p=PKG/m.get('filename').split('package://amazing_piper_description/')[1];t=mesh(p)*vector(m.get('scale'),(1,1,1));o=v.find('origin');T=frames[name]@pose(vector(o.get('xyz')) if o is not None else (0,0,0),rpy_matrix(vector(o.get('rpy'))) if o is not None else None);t=t@T[:3,:3].T+T[:3,3]
            c=v.find('material/color');colour=vector(c.get('rgba'),(.7,.7,.7,1)) if c is not None else [.7,.7,.7,1];items.append((t,colour))
            local=t@inverse[:3,:3].T+inverse[:3,3]
            if name in ['adapter_open_frame','adapter_piper_flange','piper_d_receiver'] or name.startswith('ah_'):
                close.append((local,colour))
            if name in ['piper_d_receiver','adapter_piper_flange']:receiver.append((local,colour))
    render(items,PKG/'docs/AmazingPiper_preview.png','AmazingPiper / right Amazing Hand')
    render(close,PKG/'docs/mount_preview.png','D receiver / 50 mm adapter / right hand',cam=(1.5,-2,.9))
    render(receiver,PKG/'docs/receiver_detail.png','Piper D receiver / adapter flange',cam=(1.5,-2,1.6),w=1100,h=950)
if __name__=='__main__':main()
