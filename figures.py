"""根据逐轮记录和局部修复结果绘制图 1 和图 2。"""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np


def font(size, bold=False):
    for f in (['arialbd.ttf','DejaVuSans-Bold.ttf'] if bold else ['arial.ttf','DejaVuSans.ttf']):
        try:
            return ImageFont.truetype(f,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def cases(root):
    rows = [('test',46),('test',118),('photo',23),('photo',36)]
    im=Image.new('RGB',(1500,1224),'white')
    d=ImageDraw.Draw(im)
    for j,label in enumerate(['Observed','Initial','Uniform','Adaptive','Reference']):
        d.text((163+293*j,36),label,fill='#153e4e',font=font(35,True),anchor='mm')
    for i,(split,k) in enumerate(rows):
        obs=Image.open(root/'examples'/split/f'{k:03}.png')
        n=obs.height
        r=n*5//16
        for j in range(5):
            cx=n*j+n//2
            box=(cx-r,n//2-r,cx+r,n//2+r)
            crop=obs.crop(box).resize((280,280),Image.Resampling.NEAREST)
            im.paste(crop,(23+293*j,67+289*i))
    im.save(root/'cases.png')


def curve(root):
    log=json.loads((root/'adaptive'/'11'/'trace.json').read_text())
    n=len(log)
    alt=json.loads((root/'counterfactual.json').read_text())
    im=Image.new('RGB',(1560,610),'white')
    d=ImageDraw.Draw(im)
    x=lambda i: int(146+1355*i/n)
    y=lambda v: int(532-(v-.062)*13700)
    col=['#b2491d','#165879','#287b62']
    labels=['Adaptive proposal','Kept checkpoint','Uniform replay']
    for j,label in enumerate(labels):
        a=159+460*j
        d.line((a,36,a+76,36),fill=col[j],width=7)
        d.text((a+94,36),label,fill=col[j],font=font(29,True),anchor='lm')
    for t in [.065,.070,.075,.080,.085,.090]:
        d.line((x(0),y(t),x(n),y(t)),fill='#d8e0e0',width=2)
        d.text((x(0)-20,y(t)),f'{t:.3f}',fill='#304452',anchor='rm',font=font(28))
    for i in range(n+1):
        d.text((x(i),565),str(i),fill='#304452',font=font(30),anchor='mm')
    d.line((x(0),80,x(0),532,x(n),532),fill='#748693',width=3)
    for j,data in enumerate([[e['proposal'] for e in log],[e['after'] for e in log],
                             [r['uniform'] for r in alt if r['seed']==11]]):
        pts=[(x(i),y(v)) for i,v in enumerate([log[0]['before']]+data)]
        for a,b in zip(pts[:-1],pts[1:]):
            if j==2:
                for q in np.arange(0,1,.14):
                    d.line([tuple(int(z) for z in np.array(a)+(np.array(b)-a)*s)
                            for s in [q,q+.085]],fill=col[j],width=4)
            else:
                d.line([a,b],fill=col[j],width=7-j*2)
        for a,b in pts:
            if j==0:
                d.ellipse((a-11,b-11,a+11,b+11),fill=col[j])
            elif j==1:
                d.rectangle((a-7,b-7,a+7,b+7),fill=col[j])
            else:
                d.polygon([(a,b-9),(a-10,b+9),(a+10,b+9)],fill=col[j])
    im.save(root/'curve.png')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('reference'))
    args=ap.parse_args()
    curve(args.out)
    cases(args.out)
