"""Small NumPy-only transform and closed-chain pose utilities.

The hand solver supplies passive joint STATES for visualization. It is not a
hardware controller or a rigid-body dynamics simulator.
"""
import math,json
from pathlib import Path
import numpy as np

def quat_matrix(q):
    w,x,y,z=np.asarray(q,dtype=float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def rpy_matrix(rpy):
    r,p,y=rpy;sr,cr=math.sin(r),math.cos(r);sp,cp=math.sin(p),math.cos(p);sy,cy=math.sin(y),math.cos(y)
    return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],
                     [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])
def matrix_rpy(R):
    p=math.atan2(-R[2,0],math.hypot(R[0,0],R[1,0]))
    if abs(math.cos(p))>1e-9:r=math.atan2(R[2,1],R[2,2]);y=math.atan2(R[1,0],R[0,0])
    else:r=0.;y=math.atan2(-R[0,1],R[1,1])
    return np.array([r,p,y])
def axis_matrix(axis,angle):
    a=np.asarray(axis,dtype=float);a=a/np.linalg.norm(a);x,y,z=a
    K=np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])
    return np.eye(3)+math.sin(angle)*K+(1-math.cos(angle))*(K@K)
def pose(xyz=(0,0,0),R=None):
    t=np.eye(4);t[:3,3]=xyz
    if R is not None:t[:3,:3]=R
    return t
def vector(s,default=(0,0,0)):return np.array(list(map(float,s.split()))) if s is not None else np.array(default,dtype=float)
def text(v):return ' '.join(f'{float(x):.12g}' for x in v)

class HandKinematics:
    def __init__(self,path):
        self.model=json.loads(Path(path).read_text(encoding='utf-8'))
        self.bodies=self.model['bodies'];self.sites=self.model['sites'];self.constraints=self.model['constraints']
        self.motors=self.model['motor_joint_names'];self.passive=self.model['passive_joint_names']
        self.x=np.array([self.model['initial_positions'].get(n,0.) for n in self.passive])
        self.motor_state={n:self.model['initial_positions'].get(n,0.) for n in self.motors}
        self.fixed=[pose(b['pos'],quat_matrix(b['quat'])) for b in self.bodies]
        self.site_list=list(self.sites)
    def fk(self,joints):
        out=[]
        for i,b in enumerate(self.bodies):
            T=self.fixed[i].copy()
            if b['joint_type']=='ball':
                names=b['joint_names'];angles=[joints.get(n,0.) for n in names]
                Q=axis_matrix((0,0,1),angles[0])@axis_matrix((0,1,0),angles[1])@axis_matrix((1,0,0),angles[2])
            elif b['joint_type']=='hinge':Q=axis_matrix(b['axis'],joints.get(b['joint_names'][0],0.))
            else:Q=np.eye(3)
            anchor=np.array(b['joint_pos']);T=T@pose(anchor)@pose(R=Q)@pose(-anchor)
            if b['parent']>=0:T=out[b['parent']]@T
            out.append(T)
        return out
    def residual(self,x,motors):
        states=dict(motors);states.update(zip(self.passive,x));frames=self.fk(states)
        coords={n:(frames[s['body']][:3,:3]@np.array(s['pos'])+frames[s['body']][:3,3]) for n,s in self.sites.items()}
        return np.concatenate([coords[a]-coords[b] for a,b in self.constraints])
    def solve(self,motors,max_iterations=35,tolerance=2e-6):
        target=dict(self.motor_state);target.update({n:float(v) for n,v in motors.items() if n in self.motors})
        x=self.x.copy();lam=1e-6;history=[]
        for iteration in range(max_iterations):
            raw=self.residual(x,target);r=raw/.01;err=float(np.max(np.abs(raw)));cost=float(r@r);history.append(err)
            if err<tolerance:break
            J=np.empty((len(r),len(x)));h=1e-6
            for k in range(len(x)):
                q=x.copy();q[k]+=h;J[:,k]=(self.residual(q,target)/.01-r)/h
            accepted=False
            for _ in range(9):
                step=np.linalg.solve(J.T@J+lam*np.eye(len(x)),-J.T@r)
                maximum=np.max(np.abs(step))
                if maximum>.35:step*=.35/maximum
                trial=x+step;new=self.residual(trial,target)/.01
                if new@new<cost:
                    x=trial;lam=max(1e-10,lam*.3);accepted=True;break
                lam*=10
            if not accepted:break
        error=float(np.max(np.abs(self.residual(x,target))))
        ok=error<2e-5
        if ok:self.x=x;self.motor_state=target
        states=dict(self.motor_state);states.update(zip(self.passive,self.x.tolist()))
        return states,{'converged':ok,'max_constraint_coordinate_error_m':error,'iterations':len(history)}
