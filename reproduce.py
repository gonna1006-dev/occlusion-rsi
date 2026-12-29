"""复现各组实验并比较保存的训练记录与测试指标。"""
import argparse
import json
from pathlib import Path
import numpy as np
from loop import run
from evaluate import evaluate
from counterfactual import compare
from audit import audit


def check_results(ref, new):
    def get(d,f):
        return json.loads((d/f).read_text(encoding='utf8'))
    a,b=(get(d,'locked.json') for d in (ref,new))
    if a['config']!=b['config']:
        raise ValueError('Reference configuration differs')
    print('Same final checkpoint IDs:',a['winners']==b['winners'])
    def numbers(obj):
        if isinstance(obj,dict):
            for k in sorted(obj):
                yield from numbers(obj[k])
        elif isinstance(obj,list):
            for x in obj:
                yield from numbers(x)
        elif isinstance(obj,(float,int)):
            yield float(obj)
    for f in ['summary.json','probe.json','counterfactual.json']:
        u,v=[np.array(list(numbers(get(d,f)))) for d in (ref,new)]
        print(f,'max absolute difference:',np.max(abs(u-v)))
    drift=0.
    for path in ref.glob('*/*/trace.json'):
        f=path.relative_to(ref)
        u,v=[np.array(list(numbers(get(d,f)))) for d in (ref,new)]
        drift=max(drift,np.max(abs(u-v)))
    print('max numeric difference across traces:',drift)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('rerun'))
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if args.out.exists():
        ap.error('Output directory already exists. Choose an unused --out directory.')
    run(args.out,args.smoke)
    evaluate(args.out)
    compare(args.out)
    audit(args.out)
    if not args.smoke:
        check_results(Path(__file__).resolve().parent/'reference',args.out)
