from grasp import *
m=build([.43,.13],obj=('box',[.015]*3,0))
for x in [.07,.077,.083]:
 for a in [22,26,30]:
  for dz in [0,.004]:
   try:path=plan(m,np.array([.43,.13,dz]),0,27,[x,.015,.179],-12,a,a)
   except ValueError:continue
   s,_=trial(m,path)
   print(x,a,dz,s['passed'],s['min_hold_mm'],s['forbidden_contacts'],flush=True)
