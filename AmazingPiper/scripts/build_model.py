#!/usr/bin/env python3
"""Generate the self-contained AmazingPiper descriptions from local sources."""
from pathlib import Path
import copy,json,math,re,shutil,hashlib,sys
import xml.etree.ElementTree as ET
import numpy as np
from kinematics import quat_matrix,matrix_rpy,rpy_matrix,axis_matrix,pose,vector,text

PKG=Path(__file__).resolve().parents[1];WORK=PKG.parent
NAME='amazing_piper_description'
def clean_name(s):return re.sub(r'[^a-zA-Z0-9_]','_',s).strip('_')
def tag(parent,element,**kwargs):return ET.SubElement(parent,element,{k:str(v) for k,v in kwargs.items()})
def origin(parent,xyz=(0,0,0),R=None):return tag(parent,'origin',xyz=text(xyz),rpy=text(matrix_rpy(np.eye(3) if R is None else R)))
def fixed(robot,name,parent,child,xyz=(0,0,0),R=None):
    j=tag(robot,'joint',name=name,type='fixed');origin(j,xyz,R);tag(j,'parent',link=parent);tag(j,'child',link=child);return j
def write_xml(path,root):
    ET.indent(root,space='  ');ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)
def inertial(link,mass,centre,I):
    it=tag(link,'inertial');origin(it,centre);tag(it,'mass',value=f'{mass:.12g}')
    tag(it,'inertia',ixx=f'{I[0,0]:.12g}',ixy=f'{I[0,1]:.12g}',ixz=f'{I[0,2]:.12g}',iyy=f'{I[1,1]:.12g}',iyz=f'{I[1,2]:.12g}',izz=f'{I[2,2]:.12g}')
def visual_mesh(link,name,path,rgba,xyz=(0,0,0),R=None,scale=1,collision=True):
    v=tag(link,'visual',name=name);origin(v,xyz,R);g=tag(v,'geometry');tag(g,'mesh',filename='package://'+NAME+'/'+path,scale=text([scale]*3))
    m=tag(v,'material',name=name+'_material');tag(m,'color',rgba=text(rgba))
    if collision:
        co=tag(link,'collision',name=name+'_collision');origin(co,xyz,R);g=tag(co,'geometry');tag(g,'mesh',filename='package://'+NAME+'/'+path,scale=text([scale]*3))
def snapshot():
    for d in ['urdf','meshes/piper','meshes/amazing_hand','meshes/adapter','cad','config','source_models/right_hand','launch','rviz','docs','validation','licenses']:(PKG/d).mkdir(parents=True,exist_ok=True)
    src=WORK/'piper/urdf/piper_no_gripper.urdf';dest=PKG/'source_models/piper_no_gripper.source.xml'
    if not dest.exists():shutil.copy2(src,dest)
    p=WORK/'AmazingHand/Demo/AHSimulation/AHSimulation/AH_Right/mjcf'
    for asset in (p/'assets').glob('*.stl'):shutil.copy2(asset,PKG/'meshes/amazing_hand'/asset.name)
    for source,dest in [('R-Palm_Shell','r_palm_shell'),('R-Top_Shell','r_top_shell')]:
        shutil.copy2(WORK/'AmazingHand/cad/stl'/('Amazing Hand Parts - '+source+'.stl'),PKG/'meshes/amazing_hand'/(dest+'.stl'))
    model=ET.parse(p/'robot.xml').getroot();model.find('compiler').set('meshdir','../../meshes/amazing_hand');write_xml(PKG/'source_models/right_hand/robot.xml',model)
    shutil.copy2(p/'keyframes.xml',PKG/'source_models/right_hand/keyframes.xml')
    shutil.copy2(WORK/'AmazingHand/LICENSE',PKG/'licenses/AmazingHand_LICENSE')
    for fn in ['base_link.STL']+[f'link{i}.STL' for i in range(1,7)]:shutil.copy2(WORK/'piper/urdf/meshes'/fn,PKG/'meshes/piper'/fn)
    src=WORK/'created_mesh/adapter_output_aligned'
    for source,dest in [('01_Open_frame','open_frame'),('02_Piper_flange_with_supports','piper_flange')]:
        shutil.copy2(src/(source+'.stl'),PKG/'meshes/adapter'/(dest+'.stl'))
        shutil.copy2(src/(source+'.step'),PKG/'cad'/(dest+'.step'))
    shutil.copy2(src/'Piper_AmazingHand_50mm_aligned.step',PKG/'cad/Piper_AmazingHand_50mm_aligned.step')
    shutil.copy2(WORK/'created_mesh/resolved_mount_alignment.json',PKG/'config/hand_mount_alignment.json')
    return model
def adapter_inertias():
    cached=PKG/'config/adapter_inertials.json'
    fingerprint=hashlib.sha256(b''.join((PKG/'cad'/(n+'.step')).read_bytes() for n in ['open_frame','piper_flange'])).hexdigest()
    if cached.exists():
        existing=json.loads(cached.read_text())
        if existing.get('cad_sha256')==fingerprint:return existing
    sys.path.insert(0,str(WORK/'created_mesh'))
    import build_adapter_ocp as c
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    data={'cad_sha256':fingerprint}
    for file in ['open_frame','piper_flange']:
        s=c.read_step(PKG/'cad'/(file+'.step'));p=GProp_GProps();BRepGProp.VolumeProperties_s(s,p,1e-8,True,False);q=p.CentreOfMass();I=p.MatrixOfInertia()
        data[file]=dict(mass_kg=p.Mass()*1e-9*1240,centre_m=[q.X()/1000,q.Y()/1000,q.Z()/1000],inertia_kg_m2=[[I.Value(i+1,j+1)*1e-15*1240 for j in range(3)] for i in range(3)],assumption='Uniform solid PLA, density1240 kg/m3; fasteners and board excluded')
    cached.write_text(json.dumps(data,indent=2));return data
def hand_convert(robot,model):
    bodies=list(model.find('worldbody').iter('body'));index={id(b):i for i,b in enumerate(bodies)}
    parent={id(ch):index[id(b)] for b in bodies for ch in b.findall('body')}
    materials={m.get('name'):vector(m.get('rgba'),(0.7,0.7,0.7,1)).tolist() for m in model.findall('asset/material')}
    meshes={m.get('name',Path(m.get('file')).stem):m.attrib for m in model.findall('asset/mesh')}
    actuators={a.get('joint') for a in model.find('actuator')}
    meta=dict(bodies=[],sites={},constraints=[[s.get('site1'),s.get('site2')] for s in model.find('equality')],motor_joint_names=[],passive_joint_names=[],initial_positions={},source_to_urdf_joint_map={},body_to_link={})
    body_links={id(b):'ah_'+clean_name(b.get('name')) for b in bodies};collision_parts={'r_wrist_interface','r_hand_plate','scs0009','finger_frame_1','finger_frame_2','proximal','distal','proximal_shell','distal_shell','gimbal','link'}
    key=ET.parse(PKG/'source_models/right_hand/keyframes.xml').find('keyframe/key');qpos=vector(key.get('qpos'));cursor=0
    for b in bodies:
        i=index[id(b)];pid=parent.get(id(b),-1);ln=body_links[id(b)];link=tag(robot,'link',name=ln);meta['body_to_link'][b.get('name')]=ln
        pos=vector(b.get('pos'));quat=vector(b.get('quat'),(1,0,0,0));R=quat_matrix(quat)
        js=b.findall('joint')
        if len(js)>1:raise RuntimeError('Unexpected multiple joints in a body')
        j=js[0] if js else None;jtype='fixed' if j is None else j.get('type','hinge');axis=(0,0,1) if j is None else vector(j.get('axis'),(0,0,1));anchor=(0,0,0) if j is None else vector(j.get('pos'))
        if np.linalg.norm(anchor)>1e-10:raise RuntimeError('Nonzero source joint anchor requires a dedicated frame')
        names=[]
        if j is not None:
            nm='ah_'+clean_name(j.get('name'));par=body_links[id(bodies[pid])]
            if jtype=='ball':
                qs=qpos[cursor:cursor+4];cursor+=4;angles=matrix_rpy(quat_matrix(qs));initial=[angles[2],angles[1],angles[0]]
                names=[nm+'_rz',nm+'_ry',nm+'_rx'];previous=par
                for k,(suf,ax) in enumerate([('rz',(0,0,1)),('ry',(0,1,0)),('rx',(1,0,0))]):
                    child=ln if k==2 else ln+'__'+suf
                    if k<2:tag(robot,'link',name=child)
                    uj=tag(robot,'joint',name=names[k],type='continuous');origin(uj,pos if k==0 else (0,0,0),R if k==0 else None);tag(uj,'parent',link=previous);tag(uj,'child',link=child);tag(uj,'axis',xyz=text(ax));tag(uj,'limit',effort='0',velocity='10');previous=child
                    meta['initial_positions'][names[k]]=float(initial[k])
                meta['passive_joint_names']+=names
            elif jtype=='hinge':
                names=[nm];initial=float(qpos[cursor]);cursor+=1
                rng=vector(j.get('range')) if j.get('range') else None
                uj=tag(robot,'joint',name=nm,type='revolute' if rng is not None else 'continuous');origin(uj,pos,R);tag(uj,'parent',link=par);tag(uj,'child',link=ln);tag(uj,'axis',xyz=text(axis))
                if rng is not None:tag(uj,'limit',lower=f'{rng[0]:.12g}',upper=f'{rng[1]:.12g}',effort='1',velocity='10')
                else:tag(uj,'limit',effort='0',velocity='10')
                tag(uj,'dynamics',damping='.001',friction='.1');meta['initial_positions'][nm]=initial
                if j.get('name') in actuators:meta['motor_joint_names'].append(nm)
                else:meta['passive_joint_names'].append(nm)
            else:raise RuntimeError('Unsupported source joint '+jtype)
            meta['source_to_urdf_joint_map'][j.get('name')]=names
        elif pid>=0:fixed(robot,'ah_fixed_'+clean_name(b.get('name')),body_links[id(bodies[pid])],ln,pos,R)
        meta['bodies'].append(dict(name=b.get('name'),link=ln,parent=pid,pos=pos.tolist(),quat=quat.tolist(),joint_type=jtype,joint_names=names,axis=list(axis),joint_pos=list(anchor)))
        it=b.find('inertial')
        if it is not None:
            vals=vector(it.get('fullinertia'));I=np.array([[vals[0],vals[3],vals[4]],[vals[3],vals[1],vals[5]],[vals[4],vals[5],vals[2]]]);inertial(link,float(it.get('mass')),vector(it.get('pos')),I)
        for k,g in enumerate(b.findall('geom')):
            if g.get('type')!='mesh':raise RuntimeError('Unexpected nonmesh hand visual')
            asset=meshes[g.get('mesh')];path='meshes/amazing_hand/'+Path(asset['file']).name
            scale=vector(asset.get('scale'),(1,1,1))
            if max(abs(scale-scale[0]))>1e-12:raise RuntimeError('Nonuniform source mesh scale')
            visual_mesh(link,ln+'_part_'+str(k),path,materials[g.get('material')],vector(g.get('pos')),quat_matrix(vector(g.get('quat'),(1,0,0,0))),scale[0],g.get('mesh') in collision_parts)
        for site in b.findall('site'):
            meta['sites'][site.get('name')]=dict(body=i,pos=vector(site.get('pos')).tolist())
            if not site.get('name').startswith('closing'):
                sl='ah_site_'+clean_name(site.get('name'));tag(robot,'link',name=sl);fixed(robot,sl+'_fixed',ln,sl,vector(site.get('pos')),quat_matrix(vector(site.get('quat'),(1,0,0,0))))
    if cursor!=len(qpos):raise RuntimeError('Source qpos mapping length mismatch')
    (PKG/'config/hand_kinematics.json').write_text(json.dumps(meta,indent=2))
    return meta,body_links[id(bodies[0])]
def build():
    model=snapshot();robot=ET.Element('robot',name='AmazingPiper')
    robot.append(ET.Comment('Right Amazing Hand + supplied six-axis Piper + recovered OEM D-receiver + latest STEP adapter. Kinematic model; unvalidated dynamic parameters.'))
    source=ET.parse(PKG/'source_models/piper_no_gripper.source.xml').getroot();rename={'dummy_link':'base_link','base_link':'piper_base_link',**{f'link{i}':f'piper_link{i}' for i in range(1,7)}}
    for ch in source:
        n=copy.deepcopy(ch)
        if n.tag=='link':n.set('name',rename[n.get('name')])
        if n.tag=='joint':
            if n.get('type')=='fixed':n.set('name','piper_base_fixed')
            for role in ['parent','child']:n.find(role).set('link',rename[n.find(role).get('link')])
        for mesh in n.findall('.//mesh'):mesh.set('filename','package://'+NAME+'/meshes/piper/'+Path(mesh.get('filename')).name)
        for k,mat in enumerate(n.findall('.//material')):mat.set('name',n.get('name')+'_material_'+str(k))
        robot.append(n)
    mount=json.loads((PKG/'config/piper_mount_alignment.json').read_text())
    rec=tag(robot,'link',name='piper_d_receiver');visual_mesh(rec,'piper_d_receiver','meshes/piper/d_receiver.stl',[.35,.4,.45,1])
    # Receiver mass/inertia are an explicit provisional estimate, not a CAD density claim.
    inertial(rec,.05,[0,0,-.004],np.diag([1.1e-5,1.1e-5,2e-5]))
    fixed(robot,'piper_d_receiver_mount','piper_link6','piper_d_receiver',mount['xyz_m'],rpy_matrix(mount['rpy_rad']))
    props=adapter_inertias()
    for name,file,colour in [('adapter_piper_flange','piper_flange',[.55,.6,.66,1]),('adapter_open_frame','open_frame',[.3,.57,.78,1])]:
        ln=tag(robot,'link',name=name);visual_mesh(ln,name,'meshes/adapter/'+file+'.stl',colour,scale=.001)
        v=props[file];inertial(ln,v['mass_kg'],v['centre_m'],np.array(v['inertia_kg_m2']))
    fixed(robot,'receiver_to_adapter','piper_d_receiver','adapter_piper_flange')
    fixed(robot,'adapter_frame_fixed','adapter_piper_flange','adapter_open_frame',R=np.array([[0,-1,0],[1,0,0],[0,0,1]]))
    hand_meta,hand_root=hand_convert(robot,model)
    # The source MJCF omits the two outer covers. CAD STLs share the native
    # hand-plate CAD frame, but are exported in mm rather than MJCF meters.
    plate=next(g for g in model.find('worldbody/body').findall('geom') if g.get('mesh')=='r_hand_plate')
    root_link=robot.find("link[@name='"+hand_root+"']")
    for cover in ['r_palm_shell','r_top_shell']:
        visual_mesh(root_link,'ah_'+cover,'meshes/amazing_hand/'+cover+'.stl',[.92,.93,.95,1],vector(plate.get('pos')),quat_matrix(vector(plate.get('quat'),(1,0,0,0))),scale=.001,collision=True)
    hand_mount=json.loads((PKG/'config/hand_mount_alignment.json').read_text())['hand_root_to_adapter']
    fixed(robot,'amazing_hand_mount','adapter_open_frame',hand_root,hand_mount['xyz_m'],np.array(hand_mount['rotation_matrix']))
    # Give algorithm code a stable mount frame without claiming a fingertip TCP.
    tag(robot,'link',name='hand_mount_frame');fixed(robot,'hand_mount_frame_fixed','adapter_open_frame','hand_mount_frame',[0,0,.05])
    write_xml(PKG/'urdf/AmazingPiper.urdf',robot)
    portable=copy.deepcopy(robot)
    for mesh in portable.findall('.//mesh'):mesh.set('filename','../'+mesh.get('filename').split('package://'+NAME+'/')[1])
    write_xml(PKG/'urdf/AmazingPiper.portable.urdf',portable)
    control=copy.deepcopy(robot);passives=set(hand_meta['passive_joint_names'])
    for j in control.findall('joint'):
        if j.get('name') in passives:
            j.set('type','fixed')
            for sub in ['limit','axis','dynamics']:
                x=j.find(sub)
                if x is not None:j.remove(x)
    write_xml(PKG/'urdf/AmazingPiper_control.urdf',control)
    notes=dict(arm_joints=[f'joint{i}' for i in range(1,7)],hand_motor_joints=hand_meta['motor_joint_names'],hand_passive_joints=hand_meta['passive_joint_names'],hand_closed_loop_connect_constraints=len(hand_meta['constraints']),hand_source='MJCF converted to a URDF tree; ball joints expanded as Z/Y/X hinges. Nonlinear loop solver included.',hand_root_mass_source_kg=1e-9,dynamics_note='Original hand root has placeholder mass/inertia. Hand effort/velocity defaults 1Nm/10rad/s are placeholders, not hardware ratings. Receiver 0.05kg/inertia is provisional. Adapter is uniform PLA1240kg/m3. Model is not dynamically calibrated.')
    (PKG/'config/model_notes.json').write_text(json.dumps(notes,indent=2))
    print('Generated URDF:',PKG/'urdf/AmazingPiper.urdf');print('links',len(robot.findall('link')),'joints',len(robot.findall('joint')),'actuated',6+len(hand_meta['motor_joint_names']),'passive',len(hand_meta['passive_joint_names']))
if __name__=='__main__':build()
