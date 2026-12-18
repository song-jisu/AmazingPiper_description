"""Build the requested real STEP/STL files using OpenCascade, in millimetres.

Run using Python 3.12 with cadquery-ocp-novtk 7.8.1.1 on PYTHONPATH.
No Fusion GUI or cloud service is required. Original input files are read only.
"""
from pathlib import Path
import math, json, sys, time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'.cad_runtime'))
from OCP.gp import gp_Pnt,gp_Dir,gp_Ax1,gp_Ax2,gp_Trsf,gp_Vec
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder,BRepPrimAPI_MakeCone,BRepPrimAPI_MakeBox
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse,BRepAlgoAPI_Cut,BRepAlgoAPI_Common
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRep import BRep_Builder
from OCP.TopoDS import TopoDS_Compound,TopoDS
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_SOLID,TopAbs_FACE
from OCP.STEPControl import STEPControl_Reader,STEPControl_Writer,STEPControl_AsIs
from OCP.IFSelect import IFSelect_RetDone
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.StlAPI import StlAPI_Writer
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'adapter_output'
OUT.mkdir(exist_ok=True)
LOG=[]
def log(s):
    print(s,flush=True);LOG.append(str(s))
    (OUT/'build_log.txt').write_text('\n'.join(LOG),encoding='utf-8')
def boole(a,b,operation):
    op=operation(a,b);op.SetFuzzyValue(1e-7);op.Build()
    if not op.IsDone():raise RuntimeError(operation.__name__+' failed')
    return op.Shape()
def union(a,b):return boole(a,b,BRepAlgoAPI_Fuse)
def cut(a,b):return boole(a,b,BRepAlgoAPI_Cut)
def common(a,b):return boole(a,b,BRepAlgoAPI_Common)
def cyl(r,z0,z1,x=0,y=0,r1=None):
    ax=gp_Ax2(gp_Pnt(x,y,z0),gp_Dir(0,0,1))
    return (BRepPrimAPI_MakeCylinder(ax,r,z1-z0) if r1 is None or abs(r-r1)<1e-9 else BRepPrimAPI_MakeCone(ax,r,r1,z1-z0)).Shape()
def transform(s,t):return BRepBuilderAPI_Transform(s,t,True).Shape()
def shift(s,x=0,y=0,z=0):
    t=gp_Trsf();t.SetTranslation(gp_Vec(x,y,z));return transform(s,t)
def box(dx,dy,dz,x=0,y=0,z=0,angle=0):
    s=BRepPrimAPI_MakeBox(gp_Pnt(-dx/2,-dy/2,-dz/2),dx,dy,dz).Shape()
    if angle:
        t=gp_Trsf();t.SetRotation(gp_Ax1(gp_Pnt(),gp_Dir(0,0,1)),math.radians(angle));s=transform(s,t)
    return shift(s,x,y,z)
def ring(ro,ri,z0,z1):return cut(cyl(ro,z0,z1),cyl(ri,z0-.1,z1+.1))
def nut(x,y,z0,z1):
    h=box(12,5.8,z1-z0,z=(z0+z1)/2)
    for a in (60,120):h=common(h,box(12,5.8,z1-z0,z=(z0+z1)/2,angle=a))
    return shift(h,x,y)
def volume(s):
    p=GProp_GProps();BRepGProp.VolumeProperties_s(s,p,1e-8,True,False);return abs(p.Mass())
def count(s,kind):
    e=TopExp_Explorer(s,kind);n=0
    while e.More():n+=1;e.Next()
    return n
def bounds(s):
    b=Bnd_Box();BRepBndLib.AddOptimal_s(s,b,False,False);return list(b.Get())
def valid(s):return not s.IsNull() and BRepCheck_Analyzer(s).IsValid()
def clean(s):
    u=ShapeUpgrade_UnifySameDomain(s,True,True,False);u.Build();r=u.Shape()
    if valid(r):return r
    if valid(s):
        log('Kept valid original face partitions; optional same-domain simplification rejected')
        return s
    from OCP.ShapeFix import ShapeFix_Shape
    fixer=ShapeFix_Shape(s);fixer.Perform();r=fixer.Shape()
    if not valid(r):raise RuntimeError('Geometry invalid before and after shape healing')
    log('Applied OpenCascade topology healing; result validated')
    return r
def read_step(p):
    r=STEPControl_Reader()
    if r.ReadFile(str(p))!=IFSelect_RetDone:raise RuntimeError('Cannot read '+str(p))
    r.TransferRoots();return r.OneShape()
def write_step(s,p):
    w=STEPControl_Writer();w.Transfer(s,STEPControl_AsIs)
    if w.Write(str(p))!=IFSelect_RetDone:raise RuntimeError('Cannot export '+str(p))
    check=read_step(p)
    if not valid(check):raise RuntimeError('STEP readback invalid: '+p.name)
    if count(check,TopAbs_SOLID)!=count(s,TopAbs_SOLID):raise RuntimeError('STEP solid count mismatch')
    err=abs(volume(s)-volume(check))
    # The imported hand contains 0.1 mm fillets and tolerant sewing edges.
    # STEP readers may reparameterize those faces: allow 10 ppm volume change
    # while independently enforcing a 0.01 mm bounding-box roundtrip limit.
    if err>max(.001,volume(s)*1e-5):raise RuntimeError('STEP roundtrip volume mismatch '+str(err))
    bb_error=max(abs(a-b) for a,b in zip(bounds(s),bounds(check)))
    if bb_error>.01:raise RuntimeError('STEP bounding box changed by '+str(bb_error)+' mm')
    return dict(valid=True,solid_count=count(check,TopAbs_SOLID),volume_mm3=volume(check),roundtrip_volume_error_mm3=err,roundtrip_bounds_error_mm=bb_error,size_bytes=p.stat().st_size)
def compound(shapes):
    c=TopoDS_Compound();b=BRep_Builder();b.MakeCompound(c)
    for s in shapes:b.Add(c,s)
    return c
def write_stl(s,p):
    BRepMesh_IncrementalMesh(s,.025,False,.10,True).Perform()
    w=StlAPI_Writer();w.ASCIIMode=False
    if not w.Write(s,str(p)):raise RuntimeError('STL write failed '+str(p))

def build():
    log('Building real BRep geometry with OpenCascade 7.8.1; all dimensions in mm')
    hand=read_step(ROOT/'Amazing Hand base.step')
    if not valid(hand) or count(hand,TopAbs_SOLID)!=1:raise RuntimeError('Invalid original hand STEP')
    t=gp_Trsf();t.SetValues(1,0,0,-.00111361953,0,0,-1,.00224314501,0,1,0,151)
    hand=transform(hand,t)
    log('Original hand aligned: rear face z=6, hand mating face z=50')
    fasteners=[]
    for d in (0,90,180,270):
        a=math.radians(d);x=31*math.cos(a);y=31*math.sin(a);fasteners.append((x,y))
        hand=cut(hand,cyl(1.7,5.8,19,x,y))
        hand=cut(hand,cyl(3.25,10,19,x,y))
    hand=cut(hand,box(10,14,5,0,29,26))
    for x in (-26.5,26.5):hand=union(hand,box(5.4,16,2,x,0,19))
    hand=clean(hand)
    log('Hand housing: original interface retained; 10 x 5 cable exit; tray supports')

    base=union(cyl(28,0,.5,r1=28.5),cyl(28.5,.5,6))
    base=union(base,cyl(36,3,6))
    boss=union(cyl(19.5,-6,-5.5,r1=20),cyl(20,-5.5,.05))
    boss=cut(boss,cyl(12,-6.1,.1))
    boss=cut(boss,cyl(12.5,-6.01,-5.5,r1=12))
    boss=cut(boss,box(20,50,7,28,0,-3))
    for a in (45,135):boss=cut(boss,box(1.5,60,3.1,0,0,-4.55,a))
    base=union(base,boss)
    base=cut(base,cyl(12,-6.1,6.1))
    base=union(base,ring(25.8,24.5,5.95,9))
    c=25.5/math.sqrt(2)
    for x in (-c,c):
        for y in (-c,c):
            base=cut(base,cyl(1.45,-.1,9.2,x,y))
            base=cut(base,cyl(2,3.5,9.2,x,y))
            base=cut(base,cyl(2.75,-.01,1.3,x,y,r1=1.45))
    for x,y in fasteners:
        base=cut(base,cyl(1.7,2.9,6.1,x,y))
        base=cut(base,nut(x,y,2.9,5.5))
    base=clean(base)
    log('Piper interface: smooth analytic surfaces, nominal OD57, PCD51, slotted D-flat boss')

    tray=union(box(45.6,13.6,2,0,0,21),box(49.6,9.6,2,0,0,21))
    for x in (-22.8,22.8):
        for y in (-4.8,4.8):tray=union(tray,cyl(2,20,22,x,y))
    for x in (-17,17):
        for y in (-5.75,5.75):tray=cut(tray,box(3,1.5,2.2,x,y,21))
    tray=clean(tray)
    parts=[('01_Hand_housing',hand),('02_Piper_flange',base),('03_Board_tray',tray)]
    info={}
    for name,s in parts:
        ns=count(s,TopAbs_SOLID)
        if not valid(s) or ns!=1:raise RuntimeError(name+' invalid or not one solid; '+str(ns))
        info[name]=dict(valid=True,solid_count=ns,volume_mm3=volume(s),bounds_mm=bounds(s),face_count=count(s,TopAbs_FACE))
        log(name+': valid one solid, '+str(round(volume(s),2))+' mm3')
    board=box(48,12,15,0,0,29.5)
    fits={}
    for i,(name,s) in enumerate(parts):
        pairs=[('board',board)]+parts[i+1:]
        for other,t in pairs:
            v=volume(common(s,t));fits[name+'__'+other]=v
            if v>1e-4:raise RuntimeError('Collision '+name+' / '+other+': '+str(v)+' mm3')
    log('All three parts and 48 x 12 x 15 board envelope: zero volume interference')

    files={}
    for name,s in parts:
        files[name+'.step']=write_step(s,OUT/(name+'.step'))
        write_stl(s,OUT/(name+'.stl'))
    assembly=compound([s for _,s in parts])
    main=OUT/'Piper_AmazingHand_50mm.step'
    files[main.name]=write_step(assembly,main)
    # Reference geometry is kept separate from the fabrication assembly.
    section=cut(hand,box(100,50,100,0,25,25))
    review=compound([section,base,tray,board])
    write_step(review,OUT/'REVIEW_ONLY_section_with_board.step')
    report=dict(status='GENERATED_AND_REOPENED_IN_OPENCASCADE',units='mm',mating_plane_distance_mm=50,overall_height_mm=56,board_user_dimensions_mm=[46,10,13],board_clearance_mm=[48,12,15],cable_hole_mm=[10,5],source_stl_interpretation='Unitless STL scaled by 0.1: nominal OD57 mm. Accepted working interpretation; physical fit not measured.',hand_interface='Original STEP mating features retained',parts=info,overlap_volumes_mm3=fits,step_files=files,construction='3 printable parts for board insertion and Piper fastener access',hardware='4 x M3 service screws, clearance D3.4 mm, nut pockets A/F5.8 mm; original Piper holes nominal D2.9 on PCD51 reproduced from source',physical_validation='CAD topology and clearance only; no load/strength or hardware fit test')
    (OUT/'validation_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    # Save individual shape BReps for reproducible rendering without changing files.
    from OCP.BRepTools import BRepTools
    for name,s in parts+[('review_housing',section),('board_envelope',board)]:BRepTools.Write_s(s,str(OUT/(name+'.brep')))
    log('SUCCESS: actual STEP and STL exported; every STEP reopened and validated')
    return parts,board,section

if __name__=='__main__':
    try:build()
    except Exception:
        import traceback;log(traceback.format_exc());raise
