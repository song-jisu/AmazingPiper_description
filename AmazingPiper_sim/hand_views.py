"""Offline URDF inspection. Reuses the pose and calibration of overlay.jpg."""
import os
os.environ.setdefault("MUJOCO_GL","egl")
from mujoco.egl import GLContext
from OpenGL import GL as g
from PIL import Image, ImageDraw, ImageFont
import json
import os
os.environ.setdefault('AMAZINGPIPER_ADAPTER_DEG','0')  # Historical scan baseline
from model import ROOT, robot, fk, origin, vector, pose, axis_matrix, trimesh, np
from pathlib import Path

out=Path(__file__).resolve().parent/'results/zero'
f=np.load(out/'rgbd.npz')
T=np.array(json.loads((out.parent/'real_check/105905/candidate.json').read_text())['T_base_cam'])
q=np.radians(json.loads((out/'comparison.json').read_text())['model_input_deg'])
L=fk(f['q'][-1],q)
W=L['ah_r_wrist_interface']
F=L['piper_link6']
colors=['#13b9aa','#5561cd','#f68a2b','#e54860','#778ca0','#778ca0','#394757']
parts=[]
pins=[]
for link in robot.findall('link'):
    k=link.get('name')
    if not k.startswith('ah_') and not (os.environ.get('AMAZINGPIPER_ADAPTER_DEG')=='90' and k in ('adapter_open_frame','adapter_piper_flange','piper_d_receiver')): continue
    A=np.linalg.inv(W)@L[k]
    if k.startswith(('ah_std00333','ah_parallel_pin_2_x_10')) and not k.endswith(('_2','_3','_4')):
        pins.append(A[:3,3])
    for v in link.findall('visual'):
        m=v.find('geometry/mesh')
        path=ROOT/m.get('filename').split('amazing_piper_description/')[1]
        mesh=trimesh.load_mesh(path,process=False)
        mesh.vertices*=vector(m.get('scale'),(1,1,1))
        mesh.apply_transform(A@origin(v))
        group={'r_palm_shell':0,'r_top_shell':1}.get(path.stem,6)
        if path.stem in ('distal_shell','proximal_shell','distal','proximal'):
            group=2 if k.endswith('_4') else 4 if k.endswith(('_2','_3')) else 3
        parts.append((group, np.ascontiguousarray(mesh.triangles.reshape(-1,3),np.float32),
                      np.ascontiguousarray(mesh.face_normals.repeat(3,axis=0),np.float32)))
pins=np.array(pins+[(np.linalg.inv(W)@L['ah_site_tip1'])[:3,3]])
print('index landmarks mm',pins*1000)
size=480
n=size*3
ctx=GLContext(n,n)
ctx.make_current()
g.glBindFramebuffer(g.GL_FRAMEBUFFER,int(g.glGenFramebuffers(1)))
for fmt,attachment in [(g.GL_RGB8,g.GL_COLOR_ATTACHMENT0),(g.GL_DEPTH_COMPONENT24,g.GL_DEPTH_ATTACHMENT)]:
    g.glBindRenderbuffer(g.GL_RENDERBUFFER,int(g.glGenRenderbuffers(1)))
    g.glRenderbufferStorage(g.GL_RENDERBUFFER,fmt,n,n)
    g.glFramebufferRenderbuffer(g.GL_FRAMEBUFFER,attachment,g.GL_RENDERBUFFER,int(g.glGetIntegerv(g.GL_RENDERBUFFER_BINDING)))
assert g.glCheckFramebufferStatus(g.GL_FRAMEBUFFER)==g.GL_FRAMEBUFFER_COMPLETE
g.glViewport(0,0,n,n)
g.glClearColor(.943,.96,.977,1)
for opt in [g.GL_DEPTH_TEST,g.GL_LIGHTING,g.GL_LIGHT0,g.GL_COLOR_MATERIAL]:
    g.glEnable(opt)
g.glLightfv(g.GL_LIGHT0,g.GL_POSITION,[-.4,.7,1,0])
g.glLightfv(g.GL_LIGHT0,g.GL_DIFFUSE,[.72]*3+[1])
g.glLightModelfv(g.GL_LIGHT_MODEL_AMBIENT,[.43]*3+[1])
g.glEnableClientState(g.GL_VERTEX_ARRAY)
g.glEnableClientState(g.GL_NORMAL_ARRAY)
x0,y0,d=470,390,330
def render(view, depth=False, shell=False):
    g.glClear(g.GL_COLOR_BUFFER_BIT|g.GL_DEPTH_BUFFER_BIT)
    g.glMatrixMode(g.GL_PROJECTION)
    g.glLoadIdentity()
    if isinstance(view,int):
        K=f['K']
        u,v=K[:2,2]-[x0,y0]
        g.glFrustum(-u*.1/K[0,0],(d-u)*.1/K[0,0],(v-d)*.1/K[1,1],v*.1/K[1,1],.1,2)
        roll=pose(R=axis_matrix(np.array([0.,0.,1.]),np.radians(view)))
        M=np.diag([1,-1,-1,1])@np.linalg.inv(T)@F@roll@np.linalg.inv(F)@W
    else:
        g.glOrtho(-.10,.10,-.10,.10,.1,2)
        right={'palm':[0,1,0],'back':[0,-1,0],'side':[1,0,0]}[view]
        up=[0,0,1]
        M=pose(R=np.array([right,up,np.cross(right,up)]))
        M[:3,3]=[-.014 if view=='side' else 0,-.078,-1]
    g.glMatrixMode(g.GL_MODELVIEW)
    g.glLoadMatrixd(M.T.copy())
    for i,verts,norms in parts:
        if shell and i not in (0,1): continue
        if view=='side' and i not in (0,1,3): continue
        g.glColor3ub(*bytes.fromhex(colors[i][1:]))
        g.glVertexPointer(3,g.GL_FLOAT,0,verts)
        g.glNormalPointer(g.GL_FLOAT,0,norms)
        g.glDrawArrays(g.GL_TRIANGLES,0,len(verts))
    if depth:
        buffer=g.glReadPixels(0,0,n,n,g.GL_DEPTH_COMPONENT,g.GL_FLOAT)
        z=np.frombuffer(buffer,dtype=np.float32).reshape(n,n)[::-1]
        idx=((np.arange(d)+.5)*n/d).astype(int)
        return .2/(2-1.9*z[np.ix_(idx,idx)])
    raw=g.glReadPixels(0,0,n,n,g.GL_RGB,g.GL_UNSIGNED_BYTE)
    im=Image.frombytes('RGB',(n,n),raw).transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize((size,size),Image.Resampling.LANCZOS)
    if view=='side':
        draw=ImageDraw.Draw(im)
        uv=(pins@M[:2,:3].T+M[:2,3])*[2400,-2400]+240
        draw.line(list(map(tuple,uv)),fill='#182a41',width=4)
        for j,(x,y) in enumerate(uv):
            draw.ellipse((x-7,y-7,x+7,y+7),fill='white',outline='#182a41',width=3)
            tx,ty=[(100,142),(216,41),(382,41)][j]
            draw.line([(x,y-7),(tx,ty+14)],fill='#182a41',width=2)
            label(draw,(tx,ty),f'{pins[j,0]*1000:+.1f}',19,anchor='mm',bold=True)
        label(draw,(240,445),'손등   ←     X (mm)     →   손바닥',18,anchor='mm')
    return im
def label(draw,pos,s,sz,anchor='lm',bold=False):
    style='Bold' if bold else 'Regular'
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+style+'.ttc',sz,index=1)
    draw.text(pos,s,font=font,fill='#15273f',anchor=anchor)
if __name__=='__main__':
    sheet=Image.new('RGB',(1520,1240),'white')
    draw=ImageDraw.Draw(sheet)
    label(draw,(26,43),'AmazingHand   /   오른손 굽힘 방향',32,bold=True)
    for i,name in enumerate(['손바닥','손등','엄지','검지','중지·약지']):
        x=745+i*148
        draw.rounded_rectangle((x,32,x+22,54),5,fill=colors[i])
        label(draw,(x+31,42),name,21)
    photo=Image.fromarray(f['rgb'][y0:y0+d,x0:x0+d,::-1]).resize((size,size))
    for i,(view,title) in enumerate(zip([None,0,80,'palm','back','side'],
        ['실물  ·  D435i','카메라 시점  ·  현재 URDF','카메라 시점  ·  손목 +80° 가설','손바닥 쪽','손등 쪽','옆면  ·  검지 굽힘'])):
        x,y=20+500*(i%3),82+543*(i//3)
        label(draw,(x+5,y+19),title,23,bold=True)
        sheet.paste(photo if view is None else render(view),(x,y+46))
    label(draw,(25,1196),'모델은 AHControl 예시 영점값을 사용했다. 옆면에서는 손바닥과 손등 커버, 검지만 표시했다. 숫자는 손목 좌표계의 X 위치이다.',21)
    sheet.save(out/'hand_views.png')
    ctx.free()
