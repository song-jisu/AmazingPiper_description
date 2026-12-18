from pathlib import Path
import math,json
import build_adapter_ocp as c
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.TopAbs import TopAbs_FACE
from OCP.TopoDS import TopoDS
from OCP.TopExp import TopExp_Explorer
from OCP.GeomAbs import GeomAbs_Cylinder
ROOT=Path(__file__).parent
def hand_holes(frame):
    holes=[];e=TopExp_Explorer(frame,TopAbs_FACE)
    while e.More():
        f=TopoDS.Face_s(e.Current());a=BRepAdaptor_Surface(f,True)
        if a.GetType()==GeomAbs_Cylinder:
            cy=a.Cylinder();p=cy.Location();axis=cy.Axis().Direction();bb=c.bounds(f)
            if abs(cy.Radius()-1.5)<1e-5 and abs(axis.Z())>.999 and bb[2]>45 and bb[5]>49:
                xy=(p.X(),p.Y())
                if not any(math.dist(xy,v)<.01 for v in holes):holes.append(xy)
        e.Next()
    return sorted(holes)
def check(frame,flange):
    holes=hand_holes(frame);results=[]
    for x,y in holes:
        tools={
          'shaft_d4_z6p1_to43':c.cyl(2,6.1,43,x,y),
          'holder_d8_z6p1_to40':c.cyl(4,6.1,40,x,y),
          'head_clearance_d5p5_z43_to46':c.cyl(2.75,43,45.999,x,y),
        }
        collisions={name:c.volume(c.common(frame,t)) for name,t in tools.items()}
        results.append(dict(x=x,y=y,angle_deg=math.degrees(math.atan2(y,x)),frame_collision_mm3=collisions))
    pip=[]
    for x in (-25.5/math.sqrt(2),25.5/math.sqrt(2)):
        for y in (-25.5/math.sqrt(2),25.5/math.sqrt(2)):
            v=c.volume(c.common(flange,c.cyl(1.4,-.1,9.1,x,y)))
            pip.append(dict(x=x,y=y,clear_diameter_test_mm=2.8,collision_mm3=v))
    return dict(hand_holes=results,piper_axial_holes=pip,assembly_assumption='Piper flange and board removed; access from open bottom. Only adapter geometry checked; real hand screw type/geometry not provided.')
if __name__=='__main__':
    out=ROOT/'adapter_output_open'
    result=check(c.read_step(out/'01_Open_frame.step'),c.read_step(out/'02_Piper_flange.step'))
    (out/'fastener_access_audit_before.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
