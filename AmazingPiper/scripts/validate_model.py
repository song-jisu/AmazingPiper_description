#!/usr/bin/env python3
"""Offline structural, transform and closed-chain checks; no ROS installation needed."""
from pathlib import Path
import json,time,sys,xml.etree.ElementTree as ET
import numpy as np
from kinematics import HandKinematics,pose,rpy_matrix,axis_matrix,vector
PKG=Path(__file__).resolve().parents[1]

def urdf_fk(root,states):
    links={x.get('name') for x in root.findall('link')};joints=root.findall('joint')
    children={j.find('child').get('link') for j in joints};roots=links-children
    assert len(roots)==1,roots
    frames={next(iter(roots)):np.eye(4)};pending=list(joints)
    while pending:
        count=len(pending)
        for j in pending[:]:
            p=j.find('parent').get('link');c=j.find('child').get('link')
            if p not in frames:continue
            o=j.find('origin');T=pose(vector(o.get('xyz')) if o is not None else (0,0,0),rpy_matrix(vector(o.get('rpy'))) if o is not None else None)
            if j.get('type')!='fixed':T=T@pose(R=axis_matrix(vector(j.find('axis').get('xyz')),states.get(j.get('name'),0.)))
            frames[c]=frames[p]@T;pending.remove(j)
        assert len(pending)<count,'Disconnected/cyclic graph'
    assert set(frames)==links
    return frames

def validate():
    root=ET.parse(PKG/'urdf/AmazingPiper.urdf').getroot();links=root.findall('link');joints=root.findall('joint')
    assert len({x.get('name') for x in links})==len(links)
    assert len({x.get('name') for x in joints})==len(joints)
    assert len({j.find('child').get('link') for j in joints})==len(joints)
    assert len(links)==len(joints)+1
    for m in root.findall('.//mesh'):
        assert (PKG/m.get('filename').split('package://amazing_piper_description/')[1]).is_file()
        assert np.all(vector(m.get('scale'),(1,1,1))>0)
    for file in ['AmazingPiper.portable.urdf','AmazingPiper_control.urdf']:
        u=ET.parse(PKG/'urdf'/file).getroot();urdf_fk(u,{})
        if 'portable' in file:
            for m in u.findall('.//mesh'):assert (PKG/'urdf'/m.get('filename')).is_file()
    model=HandKinematics(PKG/'config/hand_kinematics.json');rng=np.random.default_rng(481)
    max_transform=0.
    for _ in range(4):
        states={n:float(rng.uniform(-.15,.15)) for n in model.motors+model.passive};frames=urdf_fk(root,states);hf=model.fk(states)
        mount=frames['ah_r_wrist_interface']
        for b,T in zip(model.bodies,hf):max_transform=max(max_transform,float(np.max(np.abs(frames[b['link']]-mount@T))))
    assert max_transform<1e-10,max_transform
    results=[]
    for amount in [0.,.04,.08,.12,0.,-.04]:
        command={n:amount*(1 if i%2==0 else .5) for i,n in enumerate(model.motors)}
        start=time.perf_counter();states,stats=model.solve(command);stats['command_amplitude_rad']=amount;stats['elapsed_s']=time.perf_counter()-start;results.append(stats)
        print('CLOSED LOOP',stats,flush=True)
        assert stats['converged'],stats
    hand=json.loads((PKG/'config/hand_mount_alignment.json').read_text());piper=json.loads((PKG/'config/piper_mount_alignment.json').read_text())
    hand_error=max(x['residual_mm'] for x in hand['hand_fasteners']);assert hand_error<1e-6;assert piper['bolt_pattern_max_error_mm']<.08
    zero=urdf_fk(root,{})
    palm=zero['ah_r_wrist_interface'][:3,:3]@np.array(hand['palm_normal_in_hand'])
    for model in [root]+[ET.parse(PKG/'urdf'/f).getroot() for f in ['AmazingPiper.portable.urdf','AmazingPiper_control.urdf']]:
        joint=model.find("joint[@name='adapter_frame_fixed']")
        assert joint.get('type')=='fixed'
        np.testing.assert_allclose(vector(joint.find('origin').get('rpy')),[0,0,np.pi/2],atol=1e-10)
    np.testing.assert_allclose(palm,zero['adapter_piper_flange'][:3,:3] @ [0.5,np.sqrt(3)/2,0],atol=1e-9)
    wrist_in_adapter=np.linalg.inv(zero['adapter_open_frame'])@zero['ah_r_wrist_interface']
    targets=np.array([[*h['matched_adapter_xy_mm'],50] for h in hand['hand_fasteners']])
    measured=np.array([(wrist_in_adapter@np.r_[h['point_in_hand'],1])[:3]*1000 for h in hand['hand_fasteners']])
    generated_hole_error=float(np.max(np.min(np.linalg.norm(measured[:,None,:]-targets[None,:,:],axis=2),axis=1)))
    assert generated_hole_error<1e-6,generated_hole_error
    radial=json.loads((PKG/'validation/receiver_radial_alignment.json').read_text());radial_error=max(v['axis_error_mm'] for v in radial);assert radial_error<.01
    report=dict(status='PASS',links=len(links),joints=len(joints),motor_joints=14,passive_joint_coordinates=48,root='base_link',max_urdf_mjcf_tree_transform_error=max_transform,hand_holes=len(hand['hand_fasteners']),hand_max_hole_axis_error_mm=hand_error,hand_wrist_frame_intersection_mm3=hand['hand_wrist_adapter_overlap_mm3'],piper_rotor_holes=6,piper_rotor_max_axis_error_mm=piper['bolt_pattern_max_error_mm'],piper_radial_holes=4,piper_radial_max_axis_error_mm=radial_error,closed_loop_trials=results,checks_not_run=['ROS2 runtime and RViz unavailable on Windows host','Physical fit and screw engagement not measured','Rigid-body dynamics and hardware command paths not validated'])
    report['palm_normal_in_base_at_zero_joints']=palm.tolist()
    report['palm_angle_from_downward_deg']=float(np.degrees(np.arccos(np.clip(-palm[2],-1,1))))
    report['generated_urdf_hand_hole_axis_error_mm']=generated_hole_error
    (PKG/'validation/model_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    return report
if __name__=='__main__':validate()
