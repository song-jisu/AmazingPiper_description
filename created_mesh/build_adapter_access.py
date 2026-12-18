"""Restore source Piper radial holes and make bottom driver access serviceable."""
from pathlib import Path
import math,json,shutil
import build_adapter_ocp as c
from build_adapter_open import window
from audit_fastener_access import check as audit
from OCP.gp import gp_Pnt,gp_Dir,gp_Ax1,gp_Ax2,gp_Trsf
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder,BRepPrimAPI_MakeCone
from OCP.BRepTools import BRepTools
from OCP.TopAbs import TopAbs_SOLID

ROOT=Path(__file__).parent
OUT=ROOT/'adapter_output_access'
OUT.mkdir(exist_ok=True)
c.OUT=OUT;c.LOG=[]

def radial_cylinder(radius,r0,r1,angle,z=-3.5):
    a=math.radians(angle);ux,uy=math.cos(a),math.sin(a)
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(r0*ux,r0*uy,z),gp_Dir(ux,uy,0)),radius,r1-r0).Shape()

def build():
    c.log('Restoring source four radial D-boss screw holes; relocating board supports to detachable flange')
    original=c.read_step(ROOT/'adapter_output'/'01_Hand_housing.step')
    flange=c.read_step(ROOT/'adapter_output_open'/'02_Piper_flange.step')
    w=window();frame=c.cut(original,w)
    t=gp_Trsf();t.SetRotation(gp_Ax1(gp_Pnt(),gp_Dir(0,0,1)),math.pi/2)
    frame=c.cut(frame,c.transform(w,t))
    frame=c.cut(frame,c.box(10,26,5,10,27,12.5))
    frame=c.clean(frame)
    # Source STL measured at scale 0.1: the four D-boss bores have ID2.5,
    # centres at original z=-43.4, i.e. z=-3.5 in this assembly.
    radial_tests=[]
    for angle in (45,135,225,315):
        a=math.radians(angle);ux,uy=math.cos(a),math.sin(a)
        flange=c.cut(flange,radial_cylinder(1.25,10.5,22,angle))
        # 0.3 mm nominal 45-degree entry chamfer: ID2.5 -> OD3.1 at r20.
        entry=BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(19.7*ux,19.7*uy,-3.5),gp_Dir(ux,uy,0)),1.25,2.55,1.3).Shape()
        flange=c.cut(flange,entry)
    # Same two board-end resting surfaces at z22, now part of the lower
    # removable flange. Removing the flange removes every tool obstruction.
    for x in (-22,22):
        for y in (-6,6):flange=c.union(flange,c.cyl(2,5.8,19.6,x,y))
        flange=c.union(flange,c.box(5.5,16,2.5,x,0,20.75))
        for y in (-6,6):flange=c.cut(flange,c.cyl(1.1,19.4,22.1,x,y))
    flange=c.clean(flange)
    parts=[('01_Open_frame',frame),('02_Piper_flange_with_supports',flange)]
    for name,s in parts:
        if not c.valid(s) or c.count(s,TopAbs_SOLID)!=1:raise RuntimeError(name+' is not a valid single solid')
    board=c.box(48,12,15,0,0,29.5)
    fits={'frame_flange':c.volume(c.common(frame,flange)),
          'frame_board':c.volume(c.common(frame,board)),
          'flange_board':c.volume(c.common(flange,board))}
    if max(fits.values())>1e-4:raise RuntimeError('Interference '+str(fits))
    # Ensure no enclosed feature has been introduced at either board end.
    contacts=[]
    for x in (-22,22):
        sl=c.common(c.box(5.5,10,.01,x,0,21.995),c.box(46,10,.02,0,0,21.995))
        contacts.append(c.volume(c.common(flange,sl)))
    if min(contacts)<.2:raise RuntimeError('Board end not supported')
    access=audit(frame,flange)
    if len(access['hand_holes'])!=9:raise RuntimeError('Expected nine original Hand D3 holes')
    for h in access['hand_holes']:
        if max(h['frame_collision_mm3'].values())>1e-4:raise RuntimeError('Hand driver path obstructed '+str(h))
    # Piper screws: prove the pilot bore and a slim external driver route.
    for angle in (45,135,225,315):
        bore=c.volume(c.common(flange,radial_cylinder(1.24,10.5,20,angle)))
        shaft=c.volume(c.common(c.compound([frame,flange]),radial_cylinder(2,20.3,55,angle)))
        radial_tests.append(dict(angle_deg=angle,axis_z_mm=-3.5,pilot_diameter_mm=2.5,entry_nominal_diameter_mm=3.1,pilot_probe_interference_mm3=bore,external_driver_d4_interference_mm3=shaft))
        if max(bore,shaft)>1e-4:raise RuntimeError('Piper radial screw path obstructed')
    if c.volume(c.cut(c.common(original,c.box(100,100,8,0,0,46)),frame))>.001:
        raise RuntimeError('Hand mating interface changed')
    files={}
    for name,s in parts:
        files[name+'.step']=c.write_step(s,OUT/(name+'.step'))
        c.write_stl(s,OUT/(name+'.stl'))
        BRepTools.Write_s(s,str(OUT/(name+'.brep')))
    assembled=c.compound([s for _,s in parts])
    main=OUT/'Piper_AmazingHand_50mm_access.step'
    files[main.name]=c.write_step(assembled,main)
    marker=c.box(46,10,1.6,0,0,22.8)
    BRepTools.Write_s(marker,str(OUT/'board_position_marker.brep'))
    c.write_step(c.compound([frame,flange,marker]),OUT/'REVIEW_ONLY_board_position.step')
    # Visualize a verified driver corridor at the previously blocked hole.
    corridor=c.union(c.cyl(4,6.1,40,21,0),c.cyl(2,39.9,43,21,0))
    c.write_step(c.compound([frame,corridor]),OUT/'REVIEW_ONLY_driver_clearance.step')
    shutil.copy2(main,ROOT/main.name)
    report=dict(status='GENERATED_AND_REOPENED_IN_OPENCASCADE',revision='radial_screws_and_bottom_driver_access',units='mm',mating_plane_distance_mm=50,overall_height_mm=56,board_clearance_mm=[48,12,15],cable_hole_mm=[10,5],parts=2,board_support_location='Detachable lower Piper flange; two resting crossbars, four risers; no board enclosure',board_end_contact_slice_volumes_mm3=contacts,overlap_volumes_mm3=fits,piper_radial_holes=radial_tests,hand_driver_access=access,assembly_order=['Attach Amazing Hand to open frame from below, with lower flange and board removed','Install lower flange on Piper; its four radial screws are accessible from outside','Join open frame to lower flange using the four separate service fasteners','Slide board in through side window onto the two rests; route cable'],driver_envelope=dict(shaft_diameter_mm=4,holder_diameter_mm=8,shaft_z_mm=[6.1,43],holder_z_mm=[6.1,40],assumed_screw_head_clearance_diameter_mm=5.5,assumed_screw_head_z_mm=[43,46],caution='Adapter-only clearance model. Real screw head/drive dimensions and actual hand assembly were not supplied. Use a long slim driver; assembled lower flange and board block bottom access.'),thread_note='Original radial pilot ID2.5 reproduced. Helical threads are not modeled; M3 tapping or an appropriate printed-thread process is required if using M3 fasteners.',step_files=files,physical_validation='No physical tool, screw or strength test performed')
    (OUT/'validation_report.json').write_text(json.dumps(report,indent=2))
    c.log('SUCCESS: four radial screw holes restored; all nine Hand driver paths clear with lower flange removed')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    try:build()
    except Exception:
        import traceback;c.log(traceback.format_exc());raise
