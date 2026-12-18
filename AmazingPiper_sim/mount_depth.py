"""Compare the same captured depth with the visible outer wrist shells only."""
import os
os.environ.setdefault('AMAZINGPIPER_ADAPTER_DEG','0')  # Historical scan baseline
from hand_views import render, f, x0, y0, d, ctx, out, np, json
z=f['z'][y0:y0+d,x0:x0+d]
rgb=f["rgb"][y0:y0+d,x0:x0+d].astype(float)
white=(rgb.min(2)>105)& (np.ptp(rgb,axis=2)<44)
y,x=np.indices(z.shape)
roi=(x+y>185)& (y>55)& (x>85)& (x<305)& (y<295)
def score(angle):
    all_depth=render(angle,depth=True)
    cover=render(angle,depth=True,shell=True)
    mask=(cover<1.5)&(abs(cover-all_depth)<.0001)
    valid=mask&(z>0)&np.isfinite(z)
    error=1000*abs(cover[valid]-z[valid])
    full=all_depth<1.5
    iou=((white&full)&roi).sum()/((white|full)&roi).sum()
    support=(full&(abs(z-all_depth)<.016)).sum()/full.sum()
    return dict(iou=round(float(iou),4),full=round(float(support),4),pixels=int(mask.sum()),valid=int(valid.sum()),median_mm=round(float(np.median(error)),2),
                support_16mm=round(float((error<16).sum()/mask.sum()),4))
try:
    scores={i:score(i) for i in range(-180,180,5)}
    print(sorted(scores.items(),key=lambda a:-a[1]['support_16mm'])[:5])
    print({k:v for k,v in scores.items() if k%30==0})
    (out/'mount_depth.json').write_text(json.dumps(scores,indent=2))
    from hand_views import Image, ImageDraw, label
    photo=Image.fromarray(rgb[:,:,::-1].astype(np.uint8)).resize((480,480))
    sheet=Image.new('RGB',(1520,1170),'white')
    draw=ImageDraw.Draw(sheet)
    for i,angle in enumerate([None,0,90,-150,80,85]):
        left,top=20+500*(i%3),12+578*(i//3)
        name={None:'실물  ·  D435i',0:'현재 URDF',90:'체결 후보',-150:'커버 깊이 비교',80:'전체 윤곽 최고',85:'전체 깊이 최고'}[angle]
        if angle: name+=f'   {angle:+d}°'
        label(draw,(left+5,top+22),name,23,bold=True)
        sheet.paste(photo if angle is None else render(angle),(left,top+46))
        if angle is not None:
            r=scores[angle]
            caption=f"윤곽 IoU  {r['iou']:.3f}     전체 깊이 일치  {100*r['full']:.1f}%"
        else: caption='J6 실측값   −43.389°'
        label(draw,(left+5,top+550),caption,19)
    sheet.save(out/'mount_comparison.png')
finally:
    ctx.free()
