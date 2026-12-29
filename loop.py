"""修复网络的训练、采样概率更新与验证集筛选。"""
import argparse
import copy
import json
import time
import platform
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scene import Bank, SHAPES

SEEDS = [11, 23, 37, 53, 71]
METHODS = ['adaptive', 'uniform', 'fixed', 'shuffled', 'raw', 'ungated']
CONFIG = dict(train=512, select=128, test=256, rounds=10, steps=32, batch=384,
              lr=.008, exploration=.25, memory=.5, cutoff=.00001, seeds=SEEDS)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


class Gate(nn.Module):
    """四个插值方向共享同一个评分网络。"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 16),
                                 nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, f, c):
        alpha = self.net(f).softmax(dim=1)
        return (alpha*c).sum(dim=1)


@torch.no_grad()
def predict(g, b):
    if g == 'distance':
        return (b.c * (-6*b.f[:, :, 3:4]).softmax(1)).sum(1)
    if g == 'contrast':
        return (b.c * (-12*b.f[:, :, :1]).softmax(1)).sum(1)
    if g == 'mean':
        return b.c.mean(1)
    return torch.cat([g(f,c) for f,c in zip(b.f.split(8192), b.c.split(8192))])


@torch.no_grad()
def errors(g, b):
    e = (predict(g, b)-b.y).abs().mean(1)
    return b.means(e).double().numpy()


def prob(err, oracle, memory, mode, cfg, rng):
    """按图像计算采样优先级，返回平滑后的误差和抽样概率。"""
    v = err if mode == 'raw' else np.maximum(err-oracle, 0)
    if memory is None:
        memory = v.copy()
    elif mode != 'fixed':
        memory = cfg['memory']*memory+(1-cfg['memory'])*v
    p = (memory+1e-8)/(memory+1e-8).sum()
    a = cfg['exploration']
    p = (1-a)*p+a/len(p)
    if mode in ('uniform', 'ungated'):
        p = np.full_like(p, 1/len(p))
    if mode == 'shuffled':
        p = rng.permutation(p)
    return memory, p


def propose(g, bank, p, cfg, seed):
    """复制上一轮保留的网络，每个候选独立初始化 Adam。"""
    cand = copy.deepcopy(g)
    opt = torch.optim.Adam(cand.parameters(), lr=cfg['lr'])
    rng = np.random.default_rng(seed)
    for _ in range(cfg['steps']):
        idx = bank.sample(p, rng.random((2, cfg['batch'])))
        pred = cand(bank.f[idx], bank.c[idx])
        loss = (pred-bank.y[idx]).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return cand


def write_json(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


def load_gate(path):
    g = Gate()
    g.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return g.eval()


def group(x):
    return {s: float(x[i::4].mean()) for i,s in enumerate(SHAPES)}


def cycle(root, mode, seed, cfg, train, val, oracle):
    assert train.split=='train' and val.split=='select'
    d = root/mode/str(seed)
    d.mkdir(parents=True)
    torch.manual_seed(seed)
    g = Gate()
    torch.save(g.state_dict(), d/'0.pt')
    score = errors(g,val).mean()
    parent, memory = 0, None
    records = []
    for t in range(1, cfg['rounds']+1):
        err = errors(g, train)
        rng = np.random.default_rng(seed*17000+t)
        memory, p = prob(err, oracle, memory, mode, cfg, rng)
        cand = propose(g, train, p, cfg, seed*1000+t)
        v = errors(cand, val)
        value = v.mean()
        keep = bool(value < score-cfg['cutoff'] or mode=='ungated')
        torch.save(cand.state_dict(), d/f'{t}.pt')
        np.savez_compressed(d/f'{t}.npz', before=err, oracle=oracle, memory=memory,
                            p=p, candidate_val=v)
        records.append(dict(round=t, parent=parent, before=score, proposal=value,
                            accept=keep, winner=t if keep else parent,
                            after=value if keep else score,
                            p_mass={k:float(z*train.n/4) for k,z in group(p).items()},
                            effective_n=float(1/(p@p)), top=int(np.argmax(p)),
                            training_group=group(err), validation_group=group(v)))
        if keep:
            g, parent, score = cand, t, value
        # 权重回退时仍保留采样统计量。
    write_json(d/'trace.json', records)
    return parent


def probe(root, cfg, train, val):
    """从相同权重出发，比较首轮、末轮和均匀采样分布。"""
    log = []
    for seed in cfg['seeds']:
        d = root/'adaptive'/str(seed)
        torch.manual_seed(9000+seed)
        origin = Gate()
        # 第二组先用均匀采样预训练一轮。
        uniform = np.full(train.n, 1/train.n)
        warm = propose(origin, train, uniform, cfg, 4000+seed)
        for stage, g in [('cold', origin), ('warm', warm)]:
            initial = errors(g,val).mean()
            for method, p in [('first',np.load(d/'1.npz')['p']),
                               ('last',np.load(d/f"{cfg['rounds']}.npz")['p']),
                               ('uniform',uniform)]:
                cand = propose(g, train, p, cfg, 8000+seed)
                log.append(dict(seed=seed, stage=stage, sampler=method,
                                before=initial, after=errors(cand,val).mean()))
    write_json(root/'probe.json',log)


def run(root, small=False):
    cfg = dict(CONFIG)
    if small:
        cfg.update(train=24,select=12,test=16,rounds=3,steps=4,seeds=[11])
    root.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    train, val = Bank('train',cfg['train']), Bank('select',cfg['select'])
    # 在附加掩膜内逐像素选出误差最小的方向，再按图取平均。
    oracle = train.means((train.c-train.y[:,None]).abs().mean(2).min(1).values).double().numpy()
    winners = {}
    for mode in METHODS:
        for seed in cfg['seeds']:
            winners[f'{mode}/{seed}'] = cycle(root,mode,seed,cfg,train,val,oracle)
        print(mode, round(time.perf_counter()-start,2),flush=True)
    probe(root,cfg,train,val)
    write_json(root/'locked.json',dict(config=cfg,winners=winners,
        seconds=time.perf_counter()-start, python=platform.python_version(),
        torch=str(torch.__version__),numpy=np.__version__, threads=torch.get_num_threads(),
        parameters=sum(t.numel() for t in Gate().parameters())))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('rerun'))
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    run(args.out,args.smoke)
