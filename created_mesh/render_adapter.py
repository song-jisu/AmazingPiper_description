from pathlib import Path
import sys,math
import numpy as np
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'.cad_runtime'))
from OCP.BRepTools import BRepTools
from OCP.TopoDS import TopoDS_Shape,TopoDS
from OCP.BRep import BRep_Builder,BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE,TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location
ROOT=Path(__file__).parent
ACCESS='--access' in sys.argv
OPEN='--open' in sys.argv or ACCESS
OUT=ROOT/('adapter_output_access' if ACCESS else 'adapter_output_open' if OPEN else 'adapter_output')
def mesh(name):
 s=TopoDS_Shape();BRepTools.Read_s(s,str(OUT/(name+'.brep')),BRep_Builder())
 BRepMesh_IncrementalMesh(s,.04,False,.12,True).Perform()
 e=TopExp_Explorer(s,TopAbs_FACE);ts=[]
 while e.More():
  f=TopoDS.Face_s(e.Current());loc=TopLoc_Location();t=BRep_Tool.Triangulation_s(f,loc)
  if t:
   v=np.array([[p.X(),p.Y(),p.Z()] for p in [t.Node(i).Transformed(loc.Transformation()) for i in range(1,t.NbNodes()+1)]])
   ix=np.array([t.Triangle(i).Get() for i in range(1,t.NbTriangles()+1)])-1
   if f.Orientation()==TopAbs_REVERSED:ix=ix[:,::-1]
   ts.append(v[ix])
  e.Next()
 return np.concatenate(ts)
im=Image.new('RGB',(1800,1050),'#f4f6f9');d=ImageDraw.Draw(im)
font_path='C:/Windows/Fonts/malgun.ttf'
def font(n):return ImageFont.truetype(font_path,n)
d.text((55,30),'Piper × Amazing Hand',font=font(42),fill='#182e43')
d.text((55,91),'기준면 간격 50 mm  |  보드 여유 공간 48 × 12 × 15 mm  |  케이블 출구 10 × 5 mm',font=font(23),fill='#506276')
cam=np.array([1.,1.8,1.4]);cam/=np.linalg.norm(cam)
right=np.array([1.8,-1,0]);right/=np.linalg.norm(right)
up=np.cross(right,cam);M=np.array([right,up,cam]).T
light=np.array([-.3,.7,1]);light/=np.linalg.norm(light)
def render(items,ox,oy,scale):
 ts=[];cs=[]
 for name,color,offset in items:
  m=mesh(name)+np.array(offset)
  normals=np.cross(m[:,1]-m[:,0],m[:,2]-m[:,0]);normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-12)
  intensity=.57+.43*np.maximum(normals@light,0)
  colors=np.clip(np.array(color)[None,:]*intensity[:,None],0,255).astype(int)
  ts.append(m@M);cs.append(colors)
 ts=np.concatenate(ts);cs=np.concatenate(cs)
 canvas=np.array(im);depth=np.full(canvas.shape[:2],-np.inf)
 for p,color in zip(ts,cs):
  x=ox+p[:,0]*scale;y=oy-p[:,1]*scale;z=p[:,2]
  x0=max(0,int(math.floor(x.min())));x1=min(im.width-1,int(math.ceil(x.max())))
  y0=max(0,int(math.floor(y.min())));y1=min(im.height-1,int(math.ceil(y.max())))
  den=(y[1]-y[2])*(x[0]-x[2])+(x[2]-x[1])*(y[0]-y[2])
  if abs(den)<1e-10 or x1<x0 or y1<y0:continue
  yy,xx=np.mgrid[y0:y1+1,x0:x1+1];xx=xx+.5;yy=yy+.5
  a=((y[1]-y[2])*(xx-x[2])+(x[2]-x[1])*(yy-y[2]))/den
  b=((y[2]-y[0])*(xx-x[2])+(x[0]-x[2])*(yy-y[2]))/den;c=1-a-b
  zz=a*z[0]+b*z[1]+c*z[2]
  sub=depth[y0:y1+1,x0:x1+1];mask=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)&(zz>sub)
  sub[mask]=zz[mask];canvas[y0:y1+1,x0:x1+1][mask]=color
 im.paste(Image.fromarray(canvas))
if OPEN:
 assembled=[('01_Open_frame',(100,160,205),(0,0,0)),('02_Piper_flange_with_supports' if ACCESS else '02_Piper_flange',(145,158,174),(0,0,0))]
 section=assembled+[('board_position_marker',(241,173,63),(0,0,0))]
else:
 assembled=[('01_Hand_housing',(100,160,205),(0,0,0)),('02_Piper_flange',(145,158,174),(0,0,0)),('03_Board_tray',(80,173,142),(0,0,0))]
 section=[('review_housing',(100,160,205),(0,0,0)),('02_Piper_flange',(145,158,174),(0,0,0)),('03_Board_tray',(80,173,142),(0,0,0)),('board_envelope',(241,173,63),(0,0,0))]
d.rounded_rectangle((35,155,885,910),radius=24,fill='white')
d.rounded_rectangle((915,155,1765,910),radius=24,fill='white')
d.text((70,177),'개방형 프레임 · 양끝 받침' if OPEN else '조립 형상',font=font(28),fill='#203a52')
d.text((950,177),'보드를 걸쳐놓는 위치' if OPEN else '내부 단면 · 보드 공간',font=font(28),fill='#203a52')
render(assembled,455,645,7.7)
render(section,1335,645,7.7)
d.text((75,820),'보드 받침을 하부 플랜지로 옮겨 드라이버 경로 확보' if ACCESS else '측벽을 열고 보드 양끝을 받치는 가로 받침만 유지' if OPEN else '하우징 + 분리형 Piper 플랜지 + 보드 트레이',font=font(23),fill='#42566b')
d.text((955,820),'주황색은 46 × 10 mm 보드의 배치 표시' if OPEN else '주황색은 보드 여유 공간을 나타내는 검토용 형상',font=font(21),fill='#42566b')
d.text((60,945),'Piper STL: 외경 57 mm로 해석하여 매끈한 원통·평면으로 재구성',font=font(23),fill='#42566b')
d.text((60,990),'주황색 얇은 판은 보드 위치 표시입니다. 실제 보드 두께와 부품 형상은 생략했으며, 높이 13 mm 공간을 확보했습니다.' if OPEN else '실제 CAD 형상을 렌더링한 이미지입니다. 주황색 보드 공간과 단면 모델은 출력용 부품이 아닙니다.',font=font(20),fill='#6a7988')
im.save(OUT/'adapter_preview.png')
print('Preview saved',OUT/'adapter_preview.png')
