"""Update only radial screw height from -3.5 to -4 mm using actual arm receiver."""
from pathlib import Path
import json,math,shutil
import build_adapter_ocp as c
from build_adapter_access import radial_cylinder
from OCP.gp import gp_Ax2,gp_Pnt,gp_Dir
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone
from OCP.TopAbs import TopAbs_SOLID
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'adapter_output_aligned';OUT.mkdir(exist_ok=True)
c.OUT=OUT;c.LOG=[]
def build():
    src=ROOT/'adapter_output_access'
    frame=c.read_step(src/'01_Open_frame.step');flange=c.read_step(src/'02_Piper_flange_with_supports.step')
    blank=c.read_step(ROOT/'adapter_output_open/02_Piper_flange.step')
    for a in (45,135,225,315):
        # Fill the previous bore/chamfer strictly inside the original body.
        flange=c.union(flange,c.common(blank,radial_cylinder(2.6,10.4,23,a,-3.5)))
    for a in (45,135,225,315):
        flange=c.cut(flange,radial_cylinder(1.25,10.5,22,a,-4))
        th=math.radians(a);u,v=math.cos(th),math.sin(th)
        flange=c.cut(flange,BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(19.7*u,19.7*v,-4),gp_Dir(u,v,0)),1.25,2.55,1.3).Shape())
    flange=c.clean(flange);assert c.valid(flange) and c.count(flange,TopAbs_SOLID)==1
    tests=[]
    for a in (45,135,225,315):
        bore=c.volume(c.common(flange,radial_cylinder(1.24,10.5,20,a,-4)))
        shaft=c.volume(c.common(c.compound([frame,flange]),radial_cylinder(2,20.3,55,a,-4)))
        assert max(bore,shaft)<1e-4
        tests.append(dict(angle_deg=a,axis_z_mm=-4,pilot_diameter_mm=2.5,entry_nominal_diameter_mm=3.1,pilot_probe_interference_mm3=bore,external_driver_d4_interference_mm3=shaft))
    board=c.box(48,12,15,0,0,29.5)
    fits={k:c.volume(c.common(x,y)) for k,x,y in [('frame_flange',frame,flange),('frame_board',frame,board),('flange_board',flange,board)]};assert max(fits.values())<1e-4
    paths={}
    for name,s in [('01_Open_frame',frame),('02_Piper_flange_with_supports',flange)]:
        paths[name+'.step']=c.write_step(s,OUT/(name+'.step'));c.write_stl(s,OUT/(name+'.stl'))
    main=OUT/'Piper_AmazingHand_50mm_aligned.step';paths[main.name]=c.write_step(c.compound([frame,flange]),main);shutil.copy2(main,ROOT/main.name)
    report=json.loads((src/'validation_report.json').read_text());report.update(revision='radial_screws_matched_to_actual_arm_receiver',radial_height_correction_mm=-.5,piper_radial_holes=tests,overlap_volumes_mm3=fits,step_files=paths)
    (OUT/'validation_report.json').write_text(json.dumps(report,indent=2));print('Aligned adapter STEP generated',main,flush=True)
if __name__=='__main__':build()
