"""合成图像、二次遮挡及四个方向的线性插值。"""
from pathlib import Path
import numpy as np
from PIL import Image
import torch

SHAPES = ("vertical", "horizontal", "square", "slanted")
DATA = Path(__file__).resolve().parent / "data"
SPLITS = {"train": 10000, "select": 20000, "test": 30000}
PHOTO = [DATA/(s+'.png') for s in (
    'astronaut', 'brick', 'camera', 'chelsea', 'clock_motion', 'coffee',
    'grass', 'gravel', 'text', 'rocket')]


def scene(seed):
    """按随机种子生成 64 × 64 的彩色纹理图。"""
    rng = np.random.default_rng(seed)
    y, x = np.indices((64, 64), dtype=np.float32)
    a, b = rng.choice([(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, -2)])
    u = (a*x + b*y) / np.hypot(a, b)
    phase = (u + rng.uniform(0, 24)) / rng.uniform(6, 19)
    kind = rng.integers(4)
    if kind == 0:
        t = (np.sin(2*np.pi*phase) + 1)/2
    elif kind == 1:
        t = (np.cos(2*np.pi*phase) > 0).astype(float)
    elif kind == 2:
        t = ((x//rng.integers(5, 16)+y//rng.integers(5, 16)) % 2)
    else:
        r = np.hypot(x-rng.uniform(15, 49), y-rng.uniform(15, 49))
        t = (np.sin(r*rng.uniform(.28, .75))+1)/2
    colors = rng.uniform(.04, .96, (3, 3))
    im = colors[0]+t[..., None]*(colors[1]-colors[0])
    if rng.random() < .6:
        cx, cy = rng.integers(16, 49, 2)
        im[(x-cx)**2+(y-cy)**2 < rng.integers(5, 17)**2] = colors[2]
    return np.clip(im + rng.uniform(-.16, .16)*(y[..., None]/64-.5), 0, 1).astype('f')


def hole(n, kind, cx, cy, scale=1):
    y, x = np.indices((n, n))
    u, v = (x-cx)/scale, (y-cy)/scale
    if kind == 0:
        return (abs(u) <= 2) & (abs(v) <= 12)
    if kind == 1:
        return (abs(u) <= 12) & (abs(v) <= 2)
    if kind == 2:
        return (abs(u) <= 6) & (abs(v) <= 6)
    if kind == 3:
        return (abs(u-.55*v) <= 3) & (abs(v) <= 12)
    raise ValueError(kind)


def observed(split, i):
    """训练和验证时先清空原遮挡区域。"""
    seed = SPLITS[split]+i
    rng = np.random.default_rng(seed+70000)
    cx, cy = rng.integers(29, 36, 2)
    p = hole(64, i % 4, cx, cy)
    im = scene(seed)
    if split == "test":
        return im, p
    m = hole(64, 0, int(rng.choice([7, 56])), 32)
    assert not (m & p).any()
    im[m] = 0
    return im, m, p


def photo(i):
    path = PHOTO[i//4]
    with Image.open(path) as im:
        # 公开图像已预处理为 128 × 128。
        rgb = im.convert("RGB")
        assert rgb.size == (128,128)
    return np.asarray(rgb, dtype='f')/255, hole(128, i % 4, 64, 64, 2)


def features(obs, missing, query):
    """沿四个方向搜索可见端点，跳过原遮挡和附加遮挡。"""
    assert np.all(missing[query])
    y, x = np.nonzero(query)
    n, m = missing.shape
    clean = obs.copy()
    clean[missing] = 0
    def ray(dy, dx):
        d = np.ones(len(y), np.int32)
        while True:
            yy, xx = y+d*dy, x+d*dx
            if ((yy<0)|(yy>=n)|(xx<0)|(xx>=m)).any():
                raise ValueError("Mask must leave a visible border")
            bad = missing[yy, xx]
            if not bad.any():
                break
            d[bad] += 1
        a = clean[yy, xx]
        y2 = (yy+dy).clip(0, n-1)
        x2 = (xx+dx).clip(0, m-1)
        b = np.where(missing[y2, x2, None], a, clean[y2, x2])
        return a, np.abs(b-a).mean(1), d.astype('f')
    cand, feats = [], []
    for dy, dx in [(0,1), (1,0), (1,1), (1,-1)]:
        left, dl, l = ray(-dy, -dx)
        right, dr, r = ray(dy, dx)
        tot = l+r
        cand.append((left*r[:, None]+right*l[:, None])/tot[:, None])
        feats.append(np.stack([np.abs(left-right).mean(1), (dl+dr)/2,
                               np.abs(dl-dr), tot/32, np.abs(l-r)/tot], 1))
    c = np.stack(cand, 1)
    delta = np.abs(c-c.mean(1, keepdims=True)).mean(2, keepdims=True)
    return np.concatenate([np.stack(feats, 1), delta], 2), c


class Bank:
    """每行对应一个待修复像素。汇总时每张图权重相同。"""
    def __init__(self, split, n):
        self.split = split
        rows, self.views = [], []
        for i in range(n):
            if split in ("train", "select"):
                obs, m, p = observed(split, i)
                f, c = features(obs, m | p, p)
            else:
                obs, p = photo(i) if split == "photo" else observed(split, i)
                corrupted = obs.copy()
                corrupted[p] = 0
                f, c = features(corrupted, p, p)
                self.views.append((obs, p))
            rows.append((f, c, obs[p].copy()))
        self.f, self.c, self.y = [torch.from_numpy(np.concatenate(col)) for col in zip(*rows)]
        self.size = torch.tensor([len(r[0]) for r in rows])
        self.start = self.size.cumsum(0)-self.size
        self.ids = torch.repeat_interleave(torch.arange(n), self.size)
        self.n = n

    def means(self, values):
        return torch.zeros(self.n).scatter_add_(0, self.ids, values)/self.size

    def sample(self, p, draws):
        i = np.minimum(np.searchsorted(np.cumsum(p), draws[0]), self.n-1)
        return self.start[i]+(torch.from_numpy(draws[1])*self.size[i]).long()
