"""Generate an offline AHControl candidate only for externally verified neutral samples."""
from pathlib import Path
import json,math,tomllib,argparse
def candidate(template,readings):
    conf=tomllib.loads(template)
    if not readings.get('torque_off') or len(readings['samples'])<20:raise ValueError('Missing torque-off samples')
    lines=[];seen=set()
    for row in conf['motors']:
        lines.extend(['[[motors]]','finger_name='+json.dumps(row['finger_name'])])
        for key in ['motor1','motor2']:
            m=row[key]
            i=m['id']
            if i in seen or m['model']!='SCS0009' or m['invert']:raise ValueError('verify mapping')
            seen.add(i)
            rec=readings['servos'][str(i)]
            if not math.isfinite(rec['span_deg']) or rec['span_deg']>1:raise ValueError('moving during measurement')
            angle=rec['median_deg']
            if not math.isfinite(angle) or abs(angle)>20:raise ValueError(f'ID {i}: outside provisional neutral review window')
            lines.extend([f'{key}.id = {i}',f'{key}.offset = {math.radians(angle):.12f}',f'{key}.invert = false',f'{key}.model = "SCS0009"'])
    if seen!=set(range(1,9)):raise ValueError('incomplete IDs')
    text='# Review only. No motor commands. Offsets in radians.\n[Fingers]\n'+'\n'.join(lines)+'\n'
    assert len(tomllib.loads(text)['motors'])==4
    return text

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('samples',type=Path)
    p.add_argument('--alignment-verified',action='store_true',required=True)
    p.add_argument('--ids-verified',action='store_true',required=True)
    args=p.parse_args()
    template=Path(__file__).resolve().parents[1]/'AmazingHand/Demo/AHControl/config/r_hand.toml'
    text=candidate(template.read_text(),json.loads(args.samples.read_text()))
    with args.samples.with_suffix('.review.toml').open('x') as f:f.write(text)
