"""由保存的模型参数重算采样概率、验证误差和各轮选择结果。"""
import argparse
import json
from pathlib import Path
import numpy as np
from loop import errors, load_gate, prob, METHODS
from scene import Bank


def audit(root):
    lock=json.loads((root/'locked.json').read_text())
    cfg=lock['config']
    train=Bank('train',cfg['train'])
    val=Bank('select',cfg['select'])
    oracle=train.means((train.c-train.y[:,None]).abs().mean(2).min(1).values).double().numpy()
    count=0
    for mode in METHODS:
        for seed in cfg['seeds']:
            d=root/mode/str(seed)
            parent=0
            memory=None
            g=load_gate(d/'0.pt')
            score=errors(g,val).mean()
            log=json.loads((d/'trace.json').read_text())
            assert len(log)==cfg['rounds']
            for i,event in enumerate(log,1):
                assert event['round']==i and event['parent']==parent
                e=errors(g,train)
                memory,p=prob(e,oracle,memory,mode,cfg,np.random.default_rng(seed*17000+i))
                cand=load_gate(d/f'{i}.pt')
                v=errors(cand,val)
                with np.load(d/f'{i}.npz') as rec:
                    for name,target in [('oracle',oracle),('before',e),('memory',memory),
                                        ('p',p),('candidate_val',v)]:
                        np.testing.assert_allclose(rec[name],target,rtol=1e-5,atol=1e-6)
                assert np.isclose(p.sum(),1) and np.all(p>0)
                np.testing.assert_allclose([event['before'],event['proposal']], [score,v.mean()],
                                           rtol=1e-5,atol=1e-6)
                keep=bool(mode=='ungated' or v.mean()<score-cfg['cutoff'])
                assert keep==event['accept']
                if keep:
                    g,score,parent=cand,v.mean(),i
                assert parent==event['winner'] and np.isclose(score,event['after'],atol=1e-6)
                count+=1
            assert lock['winners'][f'{mode}/{seed}']==parent
    print('Verified',count,'proposals, their parent chains, feedback, probabilities and decisions.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('reference'))
    audit(ap.parse_args().out)
