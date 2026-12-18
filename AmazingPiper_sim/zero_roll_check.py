from zero_compare import *
from scipy.spatial.transform import Rotation
p,ids,L,_=cloud(f['q'][-1],np.radians(q))
F=L['piper_link6']
a=transform(p[ids==7],np.linalg.inv(F))
def score(angle):
 cam=transform(a@Rotation.from_euler('z',angle,degrees=True).as_matrix().T,np.linalg.inv(T)@F)
 ok,x,y=project(cam,f['K'],z.shape)
 depth=np.full_like(z,10.)
 np.minimum.at(depth,(y,x),cam[ok,2])
 depth=cv2.erode(depth,np.ones((3,3),np.uint8))
 mask=depth<9
 err=np.abs(z-depth)
 return (np.sum(mask&(err<.016))/np.sum(mask),angle,mask)
r=[score(i) for i in range(-180,180,5)]
print([(int(y),round(float(x),2)) for x,y,_ in sorted(r,reverse=True)[:10]])
im=f['rgb'].copy()
ma=max(r)[-1]
im[ma]=im[ma]*.5+[110,90,0]
cv2.imwrite(str(out/'roll_hypothesis.png'),im[416:700,470:800])
