from pathlib import Path
import re,numpy as np,json
root=Path(__file__).parent
t=(root/'Amazing Hand base.step').read_text()
E={int(i):s.strip() for i,s in re.findall(r'#(\d+)\s*=\s*(.*?);',t,re.S)}
def refs(s):return list(map(int,re.findall(r'#(\d+)',s)))
def coords(i):return np.array(list(map(float,re.search(r'\(([-+\d.Ee,]+)\)\)',E[i])[1].split(','))))
vp={i:coords(refs(s)[0]) for i,s in E.items() if s.startswith('VERTEX_POINT')}
a=np.array(list(vp.values()));print('VERTEX BOUNDS',a.min(0),a.max(0))
def descendants(i,seen=None):
 if seen is None:seen=set()
 if i in seen:return set()
 seen.add(i)
 if i in vp:return {i}
 return set().union(*(descendants(j,seen) for j in refs(E[i]))) if refs(E[i]) else set()
for i,s in E.items():
 if not s.startswith('ADVANCED_FACE'):continue
 rf=refs(s);surf=E[rf[-1]]; vv=descendants(i); a=np.array([vp[j] for j in vv]);
 print(i,surf,'bbox',np.round(a.min(0),3),np.round(a.max(0),3),'refs',s)
for i,s in E.items():
 if s.startswith('CYLINDRICAL_SURFACE'):
  ax=E[refs(s)[0]]; ar=refs(ax)
  print('CYL',i,'r',s.split(',')[-1],'origin',coords(ar[0]),'axis',E[ar[1]])
