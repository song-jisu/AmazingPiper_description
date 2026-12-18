from pathlib import Path
import struct, json, re
import numpy as np
root=Path(__file__).parent
data=(root/'piper_base_cut.stl').read_bytes()
n=struct.unpack_from('<I',data,80)[0]
rec=np.frombuffer(data, dtype=np.dtype([('normal','<f4',(3,)),('v','<f4',(3,3)),('attr','<u2')]),offset=84,count=n)
v=rec['v'].reshape(-1,3).astype(float)
print('STL',n,'bounds',v.min(0),v.max(0),'unique',len(np.unique(v,axis=0)))
for axis in range(3):
 vals,counts=np.unique(np.round(v[:,axis],4),return_counts=True)
 ids=np.argsort(counts)[-20:]
 print('AXIS',axis,sorted(zip(vals[ids].tolist(),counts[ids].tolist())))
text=(root/'Amazing Hand base.step').read_text()
for line in text.splitlines():
 if any(s in line for s in ['CYLINDRICAL_SURFACE','CIRCLE(','SI_UNIT(','CONVERSION_BASED_UNIT']):print(line)
