"""Render the variant from its own FK without a synthetic camera rotation."""
import os
os.environ['AMAZINGPIPER_ADAPTER_DEG']='90'
from hand_views import Image, ImageDraw, label, render, ctx, out, f,x0,y0,d,size
try:
    page=Image.new('RGB',(1020,555),'white')
    draw=ImageDraw.Draw(page)
    label(draw,(20,28),'D435i  ·  실물',22,bold=True)
    label(draw,(520,28),'URDF  ·  어댑터 상부 +90°',22,bold=True)
    page.paste(Image.fromarray(f['rgb'][y0:y0+d,x0:x0+d,::-1]).resize((size,size)),(20,57))
    page.paste(render(0),(520,57))
    page.save(out/'adapter90.png')
finally:
    ctx.free()
