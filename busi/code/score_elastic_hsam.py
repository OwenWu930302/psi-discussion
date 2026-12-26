"""
彈性變形分數（不看標註）：影像彈性變形後，H-SAM 的預測有沒有跟著一起變形
  分數 = 1 − Dice( T(f(x)), f(T(x)) )，T = 彈性變形，每張取 3 個固定的變形場平均；越高 = 越不穩定（算法同 Ψ8，只是旋轉換成彈性變形）
  變形場：同特徵 loss（Bortsova 2019）的作法，U(−a, a) 再以 σ = 100 像素（512×512）高斯平滑；
          訓練時 a = 1000，平均只移動約 2 像素，對分數來說太小，這裡用 a = 5000（約 10 像素）
  同一張影像在每個模型用相同的變形場（種子 = 影像名稱）
輸入：<out>/busi_HSAM_<模型>/（epoch_249.pth、pred_last/）、<data>/（lists、vol）
輸出：<out>/busi_HSAM_<模型>/elastic_last.csv（case, split, elastic）；已有的略過
用法（H-SAM 資料夾、hsam 環境，要用顯示卡）：python score_elastic_hsam.py
"""
import argparse
import glob
import os
import sys
import zlib

import cv2
import h5py
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import zoom

sys.path.insert(0, os.getcwd())
from sam_lora_image_encoder import LoRA_Sam  # noqa: E402
from segment_anything import sam_model_registry  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--models', nargs='+', default=['psi8w3n_jepaours', 'psi8w3n_tc1', 'psi8w3n_el1', 'ctrl_el1'])
ap.add_argument('--data', default='../data/busi')
ap.add_argument('--out', default='../outputs')
ap.add_argument('--ckpt', default='checkpoints/sam_vit_b_01ec64.pth')
ap.add_argument('--epoch', type=int, default=249)
ap.add_argument('--amp', type=float, default=5000.0)
ap.add_argument('--fields', type=int, default=3)
ap.add_argument('--device', default='cuda')
args = ap.parse_args()
S, SIGMA = 512, 100.0
fy, fx = np.fft.fftfreq(S)[:, None], np.fft.rfftfreq(S)[None, :]
GAUSS = np.exp(-2 * np.pi ** 2 * SIGMA ** 2 * (fy ** 2 + fx ** 2))


def field(case, k, h, w):
    """位移場（原始影像的像素），(dy, dx)"""
    rng = np.random.default_rng([zlib.crc32(case.encode()), k])
    n = rng.uniform(-args.amp, args.amp, (2, S, S))
    d = np.fft.irfft2(np.fft.rfft2(n) * GAUSS, s=(S, S)).astype(np.float32)
    return cv2.resize(d[0], (w, h)) * h / S, cv2.resize(d[1], (w, h)) * w / S


def warp(a, dy, dx, interp, border):
    h, w = a.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(a, xs + dx, ys + dy, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


@torch.no_grad()
def predict(net, img):
    """與 predict_hsam.py 的 predict 相同"""
    x, y = img.shape
    s = zoom(img, (S / x, S / y), order=3)
    t = torch.from_numpy(s)[None, None].float().to(args.device).repeat(1, 3, 1, 1)
    o1, o2, _, _ = net(t, False, S, gt=None, mode='test')
    out = torch.argmax(torch.softmax((o1['masks'] + o2['masks']) / 2, dim=1), dim=1).squeeze(0).cpu().numpy()
    if (x, y) != out.shape:
        out = zoom(out, (x / out.shape[0], y / out.shape[1]), order=0)
    return out == 1


cases = [(sp, l.strip('\n')) for sp in ('train', 'test') for l in open(os.path.join(args.data, 'lists', f'{sp}_vol.txt')) if l.strip()]
for m in args.models:
    d = os.path.join(args.out, f'busi_HSAM_{m}')
    f = os.path.join(d, 'elastic_last.csv')
    if os.path.exists(f):
        print(f'{m}：已完成，略過')
        continue
    ck = glob.glob(os.path.join(glob.escape(d), '*', f'epoch_{args.epoch}.pth'))
    if len(ck) != 1:
        sys.exit(f'✗ {d} 找到 {len(ck)} 個 epoch_{args.epoch}.pth（應該剛好 1 個）')
    sam, _ = sam_model_registry['vit_b'](image_size=S, num_classes=1, checkpoint=args.ckpt, pixel_mean=[0, 0, 0], pixel_std=[1, 1, 1])
    net = LoRA_Sam(sam, 5).to(args.device)
    net.load_lora_parameters(ck[0])
    net.eval()
    rows = []
    for i, (sp, c) in enumerate(cases):
        with h5py.File(os.path.join(args.data, 'vol', c + '.npy.h5'), 'r') as h:
            img = h['image'][0].astype(np.float32)
        p = cv2.imread(os.path.join(d, 'pred_last', sp, c + '.png'), 0)
        if p is None:
            sys.exit(f'✗ 找不到 {d}/pred_last/{sp}/{c}.png')
        p = p > 127
        if i < 3 and dice(p, predict(net, img)) < 0.99:            # 確認權重和已存的遮罩是同一個模型
            sys.exit(f'✗ {m}：重新預測 {c} 和 pred_last 不同，請停下來檢查')
        v = []
        for k in range(args.fields):
            dy, dx = field(c, k, *img.shape)
            a = warp(p.astype(np.uint8), dy, dx, cv2.INTER_NEAREST, 0) > 0
            b = predict(net, warp(img, dy, dx, cv2.INTER_CUBIC, float(img.min())).clip(img.min(), img.max()))
            v.append(1 - dice(a, b))
        rows.append((c, sp, np.mean(v)))
        if (i + 1) % 100 == 0:
            print(f'  {m} {i + 1}/{len(cases)}', flush=True)
    t = pd.DataFrame(rows, columns=['case', 'split', 'elastic'])
    t.to_csv(f, index=False)
    print(f'{m}：測試集彈性分數中位數 {t[t.split == "test"].elastic.median():.4f} → {f}', flush=True)
    del net, sam
