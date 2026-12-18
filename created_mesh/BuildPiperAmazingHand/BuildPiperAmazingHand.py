"""Run inside Autodesk Fusion: Utilities > Scripts and Add-Ins > add this folder.

All design dimensions below are mm. Fusion's API uses cm; helpers convert once.
Only new documents and files within created_mesh/adapter_output are written.
No user documents are changed or saved and no cloud save is requested.
"""
import adsk.core, adsk.fusion
import math, json, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'adapter_output'
SOURCE = ROOT / 'Amazing Hand base.step'

# Set only after confirming the unitless source mesh is physically diameter 57 mm.
PIPER_OUTSIDE_DIAMETER_MM = 57.0
HAND_FACE_Z = 50.0
HAND_REAR_FACE_Z = 6.0   # original hand base has 44 mm axial length
BOARD_SPACE = (48.0, 12.0, 15.0)
BOARD_SPACE_BOTTOM_Z = 22.0
CABLE_OPENING = (10.0, 5.0)  # user-specified rectangular aperture, not cable dimensions
SERVICE_SCREW_PCD = 62.0
LOG = []

def log(s):
    LOG.append(str(s))
    OUT.mkdir(exist_ok=True)
    (OUT/'build_log.txt').write_text('\n'.join(LOG), encoding='utf-8')

def pt(x=0,y=0,z=0):return adsk.core.Point3D.create(x/10,y/10,z/10)
def vec(x,y,z):return adsk.core.Vector3D.create(x,y,z)

def run(context):
    app = adsk.core.Application.get()
    OUT.mkdir(exist_ok=True)
    try:
        build(app)
    except Exception:
        log(traceback.format_exc())
        app.userInterface.messageBox('Build stopped. See adapter_output/build_log.txt.\n\n'+traceback.format_exc())

def build(app):
    mgr = adsk.fusion.TemporaryBRepManager.get()
    BT = adsk.fusion.BooleanTypes

    def boolean(a,b,kind):
        if a is None or b is None:raise RuntimeError('A primitive could not be constructed')
        if not mgr.booleanOperation(a,b,kind):raise RuntimeError('Boolean operation failed')
        return a
    def union(a,b):return boolean(a,b,BT.UnionBooleanType)
    def cut(a,b):return boolean(a,b,BT.DifferenceBooleanType)
    def intersect(a,b):return boolean(a,b,BT.IntersectionBooleanType)
    def cyl(r,z0,z1,x=0,y=0,r1=None):
        return mgr.createCylinderOrCone(pt(x,y,z0),r/10,pt(x,y,z1),(r if r1 is None else r1)/10)
    def box(dx,dy,dz,x=0,y=0,z=0,angle=0):
        a=math.radians(angle)
        bb=adsk.core.OrientedBoundingBox3D.create(pt(x,y,z),vec(math.cos(a),math.sin(a),0),vec(-math.sin(a),math.cos(a),0),dx/10,dy/10,dz/10)
        return mgr.createBox(bb)
    def ring(ro,ri,z0,z1):return cut(cyl(ro,z0,z1),cyl(ri,z0-.1,z1+.1))
    def shift(body,x=0,y=0,z=0):
        m=adsk.core.Matrix3D.create();m.translation=vec(x/10,y/10,z/10)
        if not mgr.transform(body,m):raise RuntimeError('Transform failed')
        return body
    def nut_pocket(x,y,z0,z1):
        h=box(12,5.8,z1-z0,z=(z0+z1)/2)
        for angle in (60,120):intersect(h,box(12,5.8,z1-z0,z=(z0+z1)/2,angle=angle))
        return shift(h,x,y)
    def one_solid(body,label):
        if not body.isSolid or body.lumps.count != 1:
            raise RuntimeError(label+' is not one connected solid')
        log(label+': solid; volume='+str(round(body.volume*1000,3))+' mm^3; faces='+str(body.faces.count))

    # Import, copy and close a fresh source document. The original STEP is read-only.
    log('Importing original Amazing Hand STEP')
    importer=app.importManager
    imported=importer.importToNewDocument(importer.createSTEPImportOptions(str(SOURCE)))
    if imported is None:raise RuntimeError('STEP import failed')
    src_design=adsk.fusion.Design.cast(app.activeProduct)
    source_bodies=[b for b in src_design.rootComponent.bRepBodies]
    for occ in src_design.rootComponent.allOccurrences:
        source_bodies.extend([b for b in occ.component.bRepBodies])
    if len(source_bodies)!=1:raise RuntimeError('Expected exactly one source hand solid; got '+str(len(source_bodies)))
    hand=mgr.copy(source_bodies[0])
    imported.close(False)
    # Proper rotation: new X=old X, new Y=-old Z, new Z=old Y.
    # Centre of the original coaxial features is (0.00111361953, *, 0.00224314501) mm.
    tr=adsk.core.Matrix3D.create()
    tr.setWithArray([1,0,0,-0.00111361953/10, 0,0,-1,0.00224314501/10, 0,1,0,(145+HAND_REAR_FACE_Z)/10, 0,0,0,1])
    if not mgr.transform(hand,tr):raise RuntimeError('Hand alignment failed')
    log('Preserved original hand mating face, holes, arcuate slots and fillets')

    # Four accessible fasteners in the original wide rear skirt.
    fasteners=[]
    for deg in (0,90,180,270):
        a=math.radians(deg);x=SERVICE_SCREW_PCD/2*math.cos(a);y=SERVICE_SCREW_PCD/2*math.sin(a)
        fasteners.append((x,y))
        cut(hand,cyl(1.7,5.8,19,x,y))
        cut(hand,cyl(3.25,10,19,x,y))

    # Rectangular side exit: full clear width 10 mm and height 5 mm.
    cable=box(CABLE_OPENING[0],14,CABLE_OPENING[1],0,29,26)
    cut(hand,cable)
    # Internal ledges support a separately removable, rounded board tray.
    for x in (-26.5,26.5):union(hand,box(5.4,16,2,x,0,19))

    # Piper mating surfaces reconstructed as true cylinders/cones and planes.
    # Measurements fitted from STL sections; nominal dimensions remove mesh roughness.
    # Original redundant 33.4 mm solid cylinder is replaced by the hollow hand shell.
    log('Rebuilding smooth Piper interface at nominal physical OD57 mm')
    base=cyl(28,0,.5,r1=28.5)
    union(base,cyl(28.5,.5,6))
    union(base,cyl(36,3,6))
    boss=cyl(19.5,-6,-5.5,r1=20)
    union(boss,cyl(20,-5.5,.05))
    cut(boss,cyl(12,-6.1,.1))
    cut(boss,cyl(12.5,-6.01,-5.5,r1=12))
    cut(boss,box(20,50,7,28,0,-3))  # D-flat x=+18
    for angle in (45,135):cut(boss,box(1.5,60,3.1,0,0,-4.55,angle))
    union(base,boss)
    cut(base,cyl(12,-6.1,6.1))
    # Locator engages the original hand ID52 with 0.2 mm radial clearance.
    union(base,ring(25.8,24.5,5.95,9))
    piper_holes=[]
    c=25.5/math.sqrt(2)
    for x in (-c,c):
        for y in (-c,c):
            piper_holes.append((x,y))
            cut(base,cyl(1.45,-.1,9.2,x,y))
            cut(base,cyl(2,3.5,9.2,x,y))
            cut(base,cyl(2.75,-.01,1.3,x,y,r1=1.45))
    for x,y in fasteners:
        cut(base,cyl(1.7,2.9,6.1,x,y))
        cut(base,nut_pocket(x,y,2.9,5.5))

    # Tray is 49.6 x 13.6 x 2 with R2 corners; board envelope is 48 x 12 x 15.
    tray=box(45.6,13.6,2,0,0,21)
    union(tray,box(49.6,9.6,2,0,0,21))
    for x in (-22.8,22.8):
        for y in (-4.8,4.8):union(tray,cyl(2,20,22,x,y))
    for x in (-17,17):
        for y in (-5.75,5.75):cut(tray,box(3,1.5,2.2,x,y,21))

    log('Validating connected solids, board envelope and assembled interference')
    for label,b in [('Hand housing',hand),('Piper flange',base),('Board tray',tray)]:one_solid(b,label)
    board=box(*BOARD_SPACE,0,0,BOARD_SPACE_BOTTOM_Z+BOARD_SPACE[2]/2)
    doc=app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
    design=adsk.fusion.Design.cast(app.activeProduct)
    design.designType=adsk.fusion.DesignTypes.DirectDesignType
    design.unitsManager.distanceDisplayUnits=adsk.fusion.DistanceUnits.MillimeterDistanceUnits
    root=design.rootComponent
    parts=[]
    for label,b in [('01_Hand_housing',hand),('02_Piper_flange',base),('03_Board_tray',tray)]:
        occ=root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
        occ.component.name=label
        persist=occ.component.bRepBodies.add(b);persist.name=label
        parts.append((label,occ.component,persist,occ))
    # Fusion's interference analysis distinguishes contact from positive overlap.
    # Temporary intersection booleans can legitimately return an empty body, so
    # use the dedicated analysis on persisted copies for unambiguous fit checks.
    board_occ=root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
    board_occ.component.name='TEMPORARY_clearance_check'
    board_occ.component.bRepBodies.add(board)
    entities=adsk.core.ObjectCollection.create()
    for _,_,_,occ in parts:entities.add(occ)
    entities.add(board_occ)
    interference_input=design.createInterferenceInput(entities)
    interference_input.areCoincidentFacesIncluded=False
    results=design.analyzeInterference(interference_input)
    if results is None:raise RuntimeError('Interference analysis did not return a result')
    fits={'interference_count':results.count}
    if results.count:
        raise RuntimeError('Assembly or board envelope has '+str(results.count)+' interfering pair(s)')
    board_occ.deleteMe()
    log('Fusion interference analysis: zero overlaps; coincident contact faces excluded')
    exp=design.exportManager
    def export(opt):
        if not exp.execute(opt):raise RuntimeError('Export failed: '+opt.filename)
    export(exp.createSTEPExportOptions(str(OUT/'Piper_AmazingHand_50mm_assembly.step'),root))
    for label,comp,persist,_ in parts:
        export(exp.createSTEPExportOptions(str(OUT/(label+'.step')),comp))
        opt=exp.createSTLExportOptions(persist,str(OUT/(label+'.stl')))
        opt.meshRefinement=adsk.fusion.MeshRefinementSettings.MeshRefinementHigh
        opt.unitType=adsk.fusion.MeshUnits.MillimeterMeshUnit
        export(opt)
    export(exp.createFusionArchiveExportOptions(str(OUT/'Piper_AmazingHand_50mm.f3d'),root))
    # A deliberate section model is a separate review artifact, never a print part.
    section=mgr.copy(hand);cut(section,box(100,50,100,0,-25,25))
    review_doc=app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
    review_design=adsk.fusion.Design.cast(app.activeProduct)
    review_design.designType=adsk.fusion.DesignTypes.DirectDesignType
    review_root=review_design.rootComponent
    for label,b in [('Section_housing_DO_NOT_PRINT',section),('Piper_flange',base),('Board_tray',tray),('Board_clearance_48x12x15',board)]:
        body=review_root.bRepBodies.add(b);body.name=label
    if not review_design.exportManager.execute(review_design.exportManager.createSTEPExportOptions(str(OUT/'REVIEW_ONLY_section_with_board.step'),review_root)):
        raise RuntimeError('Section export failed')
    review_doc.close(False)
    doc.activate()
    app.activeViewport.fit()
    app.activeViewport.saveAsImageFile(str(OUT/'assembly_preview.png'),1600,1200)
    report=dict(status='BUILT_AND_CHECKED_IN_FUSION',units='mm',mating_plane_distance=50,overall_height=56,hand_original_preserved=True,piper_stl_physical_scale=.1,piper_source_nominal_od=57,piper_boss_od=40,piper_boss_id=24,piper_boss_flat_x=18,piper_hole_pcd=51,piper_hole_shaft_diameter=2.9,service_fasteners='4 x M3, PCD62, clearance D3.4, captive nut A/F5.8',board_clearance=BOARD_SPACE,board_supplied_dimensions=[46,10,13],cable_window=CABLE_OPENING,cable_window_corner_radius=0,overlap_volumes_mm3=fits,parts=[x[0] for x in parts])
    (OUT/'validation_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    log('SUCCESS: STEP, STL, F3D and review section exported')
    app.userInterface.messageBox('Adapter exported to:\n'+str(OUT)+'\n\n3 printable parts; mating-plane spacing 50 mm.\nInspect the Piper nominal fit before fabrication.')
