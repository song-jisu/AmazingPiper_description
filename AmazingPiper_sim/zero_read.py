"""Read-only telemetry for Amazing Hand. Run on the host with serial access."""
from rustypot import Scs0009PyController
import datetime,json,math,statistics,time
from pathlib import Path
PORT='/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AB0179638-if00'
def single(value):
    if isinstance(value,(tuple,list)):
        if len(value)!=1: raise ValueError('unexpected register shape')
        value=value[0]
    if not math.isfinite(value): raise ValueError('invalid telemetry')
    return value

def measure(c,n=25):
    info={}
    for i in range(1,9):
        if single(c.read_id(i))!=i:raise ValueError('ID mismatch')
        info[i]=dict(model=single(c.read_model_number(i)),limits=[c.read_register(i,key) for key in ('min_position_limit','max_position_limit')])
    samples=[]
    for _ in range(n):
        row=[]
        for i in info:
            if single(c.read_torque_enable(i))!=0:raise ValueError('torque enabled')
            tick=c.read_register(i,'present_position')
            deg=math.degrees(single(c.read_present_position(i)))
            lo,hi=info[i]['limits']
            if not lo<=tick<=hi:raise ValueError('position out of register range')
            row.append([tick,deg])
        samples.append(row)
        time.sleep(.04)
    for i in info:
        v=[r[i-1][1] for r in samples]
        info[i].update(median_deg=statistics.median(v),span_deg=max(v)-min(v))
    return dict(time=datetime.datetime.now().astimezone().isoformat(),port=PORT,torque_off=True,calibrated=False,servos=info,samples=samples)
if __name__=='__main__':
    c=Scs0009PyController(serial_port=PORT,baudrate=1000000,timeout=.2)
    print(json.dumps(measure(c)))
