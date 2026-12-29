"""逐轮载入自适应组更新前的权重，改用均匀采样训练一轮，记录验证误差。
"""
import argparse
import json
from pathlib import Path
import numpy as np
from loop import errors, propose, load_gate, write_json
from scene import Bank


def compare(root):
    cfg = json.loads((root/'locked.json').read_text())['config']
    train, val = Bank('train',cfg['train']), Bank('select',cfg['select'])
    rows = []
    for seed in cfg['seeds']:
        d = root/'adaptive'/str(seed)
        for event in json.loads((d/'trace.json').read_text()):
            t, parent = event['round'], event['parent']
            uniform = np.full(train.n, 1/train.n)
            g = load_gate(d/f'{parent}.pt')
            candidate = propose(g, train, uniform, cfg, seed*1000+t)
            v = errors(candidate, val).mean()
            rows.append(dict(seed=seed, step=t, parent=parent, before=event['before'],
                             adaptive=event['proposal'], uniform=v,
                             keep_adaptive=event['accept'], keep_uniform=bool(v<event['before']-cfg['cutoff'])))
    write_json(root/'counterfactual.json',rows)
    print('adaptive accepts', sum(x['keep_adaptive'] for x in rows), 'uniform accepts',
          sum(x['keep_uniform'] for x in rows), 'saved rejections',
          sum(x['keep_uniform'] and not x['keep_adaptive'] for x in rows))
    for start,end in [(1,3),(4,cfg['rounds'])]:
        delta = [x['adaptive']-x['uniform'] for x in rows if start<=x['step']<=end]
        if delta:
            print(start,end,'adaptive - uniform',round(np.mean(delta),7),'uniform wins',
                  sum(x>0 for x in delta),'of',len(delta))


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('rerun'))
    compare(ap.parse_args().out)
