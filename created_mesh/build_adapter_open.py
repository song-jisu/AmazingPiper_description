"""Open-frame revision: a board rests on two integral end supports."""
from pathlib import Path
import math,json,shutil
import build_adapter_ocp as cad
from OCP.gp import gp_Pnt,gp_Dir,gp_Ax2,gp_Trsf,gp_Ax1
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
from OCP.BRepTools import BRepTools
from OCP.TopAbs import TopAbs_SOLID,TopAbs_FACE

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'adapter_output_open'
OUT.mkdir(exist_ok=True)
cad.OUT=OUT
cad.LOG=[]

def window():
    # Rounded 32 x 26 mm openings, swept across both sides of the tube.
    w=cad.union(cad.box(28,100,26,z=29),cad.box(32,100,22,z=29))
    for x in (-14,14):
        for z in (18,40):
            s=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x,-50,z),gp_Dir(0,1,0)),2,100).Shape()
            w=cad.union(w,s)
    return w

def build():
    cad.log('Open-frame revision: two board-end supports, no enclosing tray or board compartment')
    original=cad.read_step(ROOT/'adapter_output'/'01_Hand_housing.step')
    flange=cad.read_step(ROOT/'adapter_output'/'02_Piper_flange.step')
    w=window()
    frame=cad.cut(original,w)
    tr=gp_Trsf();tr.SetRotation(gp_Ax1(gp_Pnt(),gp_Dir(0,0,1)),math.pi/2)
    frame=cad.cut(frame,cad.transform(w,tr))
    # Retain four diagonal structural posts. The large windows also remove
    # the old tray ledges and original side cable exit at z26.
    # Two 5.5 mm wide bridges attach to those posts and support board ends.
    for x in (-22,22):
        support=cad.common(cad.box(5.5,46,2.5,x,0,20.75),cad.cyl(30,19.4,22.1))
        frame=cad.union(frame,support)
        # Optional tie holes sit outside the 10 mm wide PCB footprint.
        for y in (-8,8):frame=cad.cut(frame,cad.cyl(1.1,19.4,22.1,x,y))
    # A 10 x 5 clear cable hole remains in the lower rim, offset from the M3 screw.
    frame=cad.cut(frame,cad.box(10,26,5,10,27,12.5))
    frame=cad.clean(frame)
    parts=[('01_Open_frame',frame),('02_Piper_flange',flange)]
    board_clearance=cad.box(48,12,15,0,0,29.5)
    fits={}
    for name,s in parts:
        if not cad.valid(s) or cad.count(s,TopAbs_SOLID)!=1:raise RuntimeError(name+' is not a valid single solid')
        fits[name+'__board_clearance']=cad.volume(cad.common(s,board_clearance))
    fits['frame__flange']=cad.volume(cad.common(frame,flange))
    if max(fits.values())>1e-4:raise RuntimeError('Assembly or board clearance interference: '+str(fits))
    # Verify the frame touches an actual 46 x 10 board underside at z22.
    # A 0.01 mm test slice below that plane must intersect BOTH support zones.
    contacts=[]
    for x in (-22,22):
        slice=cad.box(5.5,10,.01,x,0,21.995)
        slice=cad.common(slice,cad.box(46,10,.02,0,0,21.995))
        v=cad.volume(cad.common(frame,slice));contacts.append(v)
        if v<.2:raise RuntimeError('Missing board-end support at x='+str(x))
    # No modification reaches either robot mating interface.
    if cad.volume(cad.cut(cad.common(original,cad.box(100,100,8,0,0,46)),frame))>.001:
        raise RuntimeError('Hand mating interface unexpectedly changed')
    files={}
    for name,s in parts:
        files[name+'.step']=cad.write_step(s,OUT/(name+'.step'))
        cad.write_stl(s,OUT/(name+'.stl'))
        BRepTools.Write_s(s,str(OUT/(name+'.brep')))
    assembled=cad.compound([s for _,s in parts])
    main=OUT/'Piper_AmazingHand_50mm_open.step'
    files[main.name]=cad.write_step(assembled,main)
    # This thin plate is a placement marker only, not a claim about PCB thickness.
    marker=cad.box(46,10,1.6,0,0,22.8)
    BRepTools.Write_s(marker,str(OUT/'board_position_marker.brep'))
    cad.write_step(cad.compound([frame,flange,marker]),OUT/'REVIEW_ONLY_board_position.step')
    root_copy=ROOT/main.name
    shutil.copy2(main,root_copy)
    report=dict(status='GENERATED_AND_REOPENED_IN_OPENCASCADE',revision='open_frame_two_end_supports',units='mm',mating_plane_distance_mm=50,board_user_dimensions_mm=[46,10,13],board_clearance_mm=[48,12,15],cable_hole_mm=[10,5],cable_hole_location='Lower rim, x=10 mm, z=12.5 mm, through Y direction; clear of service screw',side_openings_mm=[32,26],window_corner_radius_mm=2,structural_posts=4,supports=dict(count=2,centres_x_mm=[-22,22],width_mm=5.5,thickness_mm=2.5,top_z_mm=22,board_end_overlap_mm=3.75,open_gap_between_supports_mm=38.5,optional_tie_hole_diameter_mm=2.2),solid_count=2,overlap_volumes_mm3=fits,board_support_test_slice_volumes_mm3=contacts,step_files=files,hand_top_interface_preservation='Verified unchanged in z42..50',piper_interface_preservation='Same flange copied from previous validated model',housing_material_volume_reduction_percent=100*(1-cad.volume(frame)/cad.volume(original)),physical_validation='Geometry and clearance verified; structural strength not physically tested',reference_board_marker='Thin display plate only. Actual PCB thickness/components were not modeled.')
    (OUT/'validation_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    cad.log('SUCCESS: open STEP exported and reopened; two valid solids; both board ends supported')
    return report

if __name__=='__main__':
    try:print(json.dumps(build(),indent=2))
    except Exception:
        import traceback;cad.log(traceback.format_exc());raise
