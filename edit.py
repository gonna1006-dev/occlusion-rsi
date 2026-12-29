"""读取模型权重，修复 RGB 图像中由白色掩膜标记的区域。"""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
import torch
from scene import features
from loop import load_gate


@torch.no_grad()
def restore(image, mask, gate):
    if mask.shape != image.shape[:2] or image.ndim != 3 or image.shape[2]!=3:
        raise ValueError('An RGB image and a matching binary mask are required')
    if not mask.any():
        return image.copy()
    f,c = features(image, mask, mask)
    pixels = [gate(u,v) for u,v in zip(torch.from_numpy(f).split(8192), torch.from_numpy(c).split(8192))]
    out = image.copy()
    out[mask] = torch.cat(pixels).numpy()
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('image',type=Path)
    ap.add_argument('mask',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--weights',type=Path,default=Path('reference/adaptive/11/3.pt'))
    args=ap.parse_args()
    if args.output.suffix.lower()!='.png' or args.output.exists():
        ap.error('Choose a new .png output path')
    im = np.asarray(Image.open(args.image).convert('RGB'),dtype='f')/255
    m = np.asarray(Image.open(args.mask).convert('L'))>=128
    result = restore(im, m, load_gate(args.weights))
    Image.fromarray(np.rint(result*255).astype('uint8')).save(args.output)
