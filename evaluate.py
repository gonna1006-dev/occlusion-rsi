"""根据训练阶段确定的模型编号计算测试集指标。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from scene import Bank, SHAPES, PHOTO
from loop import predict, load_gate, write_json, METHODS


def metrics(b, pred):
    diff = pred - b.y
    mae = b.means(diff.abs().mean(1))
    psnr = -10*torch.log10(b.means(diff.square().mean(1)).clamp_min(1e-12))
    rim, outside = [], []
    for i,(ref,mask) in enumerate(b.views):
        a = ref.copy()
        a[mask] = 0
        a[mask] = pred[b.ids==i].numpy()
        outside.append(float(np.abs(a[~mask]-ref[~mask]).max()))
        inside = mask.copy()
        for axis in [0,1]:
            for d in [-1,1]:
                inside &= np.roll(mask,d,axis)
        rim.append(np.abs(a[mask & ~inside]-ref[mask & ~inside]).mean())
    return np.stack([mae.numpy(),psnr.numpy(),rim,outside],1)


def interval(diff, clustered=False):
    # 先对随机种子取均值，再按原图配对重采样。
    if clustered:
        diff = diff.reshape(-1,4).mean(1)
    rng = np.random.default_rng(202612)
    idx = rng.integers(0,len(diff),(10000,len(diff)))
    lo,hi = np.quantile(diff[idx].mean(1),[.025,.975])
    return dict(delta=float(diff.mean()), lower=float(lo), upper=float(hi),
                wins=int((diff>0).sum()), n=len(diff))


def summarize(b, results):
    avg = {m:np.mean(v,axis=0) for m,v in results.items()}
    stats = {}
    for m,v in avg.items():
        stats[m] = dict(mae=v[:,0].mean(),psnr=v[:,1].mean(),rim=v[:,2].mean(),
                        outside_max=v[:,3].max(),
                        shape={k:v[j::4,0].mean() for j,k in enumerate(SHAPES)},
                        seed_mae=[z[:,0].mean() for z in results[m]],
                        vs_adaptive=interval(v[:,0]-avg['adaptive'][:,0],b.split=='photo'))
    return stats


def save_examples(b,preds,d):
    """各列依次为遮挡输入、等权插值、均匀采样、自适应采样和参考图。"""
    d.mkdir(parents=True,exist_ok=True)
    for i,(ref,mask) in enumerate(b.views):
        obs = ref.copy()
        obs[mask] = np.array([.82,.22,.08])
        cols = [obs]
        for name in ['mean','uniform','adaptive']:
            out = obs.copy()
            out[mask] = preds[name][b.ids==i].numpy()
            cols.append(out)
        cols.append(ref)
        image = np.rint(np.clip(np.concatenate(cols,1),0,1)*255).astype('uint8')
        Image.fromarray(image).save(d/f'{i:03}.png')


def evaluate(root):
    lock = json.loads((root/'locked.json').read_text())
    cfg = lock['config']
    models = {(m,s):load_gate(root/m/str(s)/f'{k}.pt')
              for m in METHODS for s in cfg['seeds']
              for k in [lock['winners'][f'{m}/{s}']]}
    summary = {}
    with (root/'cases.csv').open('w', newline='', encoding='utf8') as f:
        wr = csv.writer(f)
        wr.writerow(['split','case','source','shape','method','seed','mae','psnr','rim','outside_max'])
        for split,n in [('test',cfg['test']),('photo',4*len(PHOTO))]:
            b = Bank(split,n)
            results, examples = {}, {}
            systems = [(m,0,m) for m in ['mean','distance','contrast']]
            systems += [(m,s,g) for (m,s),g in models.items()]
            for m,s,g in systems:
                pred = predict(g,b)
                met = metrics(b,pred)
                results.setdefault(m,[]).append(met)
                if m in ('mean','uniform','adaptive') and s in (0,cfg['seeds'][0]):
                    examples[m]=pred
                for i,values in enumerate(met):
                    name = PHOTO[i//4].stem if split=='photo' else f'scene_{30000+i}'
                    wr.writerow([split,i,name,SHAPES[i%4],m,s,*values])
            summary[split] = summarize(b,results)
            save_examples(b,examples,root/'examples'/split)
            for m,r in summary[split].items():
                print(split,m,*(round(r[k],6) for k in ['mae','psnr','rim']))
    write_json(root/'summary.json',summary)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('rerun'))
    evaluate(ap.parse_args().out)
