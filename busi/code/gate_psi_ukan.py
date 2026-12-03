"""
門檻選模型（gating）第 1 步：U-KAN 對每張影像的預測與不看標註的 Ψ（訓練集 + 測試集）
  推論與 Ψ 和 psi-weighted-ukan 的 predict_busi.py 完全相同（切分、前處理、sigmoid ≥ 0.5、Ψ8 轉 15°）
  只是結果寫到 --out（不動 outputs/<name>/ 裡原本的 percase 與預測遮罩）
  split：train = 517 張、test = 130 張（即 U-KAN 的 val，與 H-SAM 的 test 同一批影像）
輸出：<out>/percase.csv（case, split, dice256, pred_pixels, psi1_convex, psi6_cc, psi8_rotation）
      <out>/pred/<split>/<影像>.png（256×256 預測遮罩）
      dice256 只用來事後評估，選模型時不會用到
用法（ukan 環境）：
  python gate_psi_ukan.py --ukan_dir ~/桌面/BUSI/U-KAN/Seg_UKAN --name busi_UKAN_base2 --which last --out ../outputs/gate/ukan_base2_last
"""
import argparse
import importlib.util
import os
import sys
from glob import glob

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

ap = argparse.ArgumentParser()
ap.add_argument('--ukan_dir', default=os.path.expanduser('~/桌面/BUSI/U-KAN/Seg_UKAN'))
ap.add_argument('--name', default='busi_UKAN_base2')
ap.add_argument('--which', default='last', choices=['best', 'last'])
ap.add_argument('--out', required=True)
ap.add_argument('--psi_lib', default=os.path.expanduser('~/桌面/論文/psi-weighted-nnunet/psi/run_all_psi.py'))
ap.add_argument('--angle', default=15.0, type=float)
args = ap.parse_args()
OUT = os.path.abspath(os.path.expanduser(args.out))
U = os.path.abspath(os.path.expanduser(args.ukan_dir))
sys.path.insert(0, U)
os.chdir(U)                                                       # config 裡的 data_dir 是相對於 Seg_UKAN
import archs                                                      # noqa: E402
from albumentations import Compose, Resize                       # noqa: E402
from albumentations.augmentations import transforms              # noqa: E402
from sklearn.model_selection import train_test_split             # noqa: E402

D = f'outputs/{args.name}'
config = yaml.load(open(f'{D}/config.yml'), Loader=yaml.FullLoader)
ck = f'{D}/model.pth' if args.which == 'best' else f'{D}/model_last.pth'
os.path.exists(ck) or sys.exit(f'找不到 {ck}')
config.get('move_to_train') and sys.exit('此模型有 move_to_train，測試集不是 130 張，不適用')
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = archs.__dict__[config['arch']](config['num_classes'], config['input_channels'], config['deep_supervision'],
                                       embed_dims=config['input_list'], no_kan=config.get('no_kan', False))
model.load_state_dict(torch.load(ck, map_location='cpu'), strict=True)
model.to(dev).eval()
print(f'模型：{U}/{ck}')

spec = importlib.util.spec_from_file_location('psi_lib', args.psi_lib)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

base = os.path.join(config['data_dir'], config['dataset'])
ids = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob(os.path.join(base, 'images', '*.png')))
tr, va = train_test_split(ids, test_size=0.2, random_state=config['dataseed'])
tf = Compose([Resize(config['input_h'], config['input_w']), transforms.Normalize()])


@torch.no_grad()
def predict(img):
    x = tf(image=img)['image'].astype('float32') / 255
    x = torch.from_numpy(x.transpose(2, 0, 1))[None].to(dev)
    return (torch.sigmoid(model(x))[0, 0] >= 0.5).cpu().numpy()


def rotate(a, ang, border, interp):
    h, w = a.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return cv2.warpAffine(a, M, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


rows = []
for sp, lst in (('train', tr), ('test', va)):
    od = os.path.join(OUT, 'pred', sp)
    os.makedirs(od, exist_ok=True)
    for k, c in enumerate(lst):
        img = cv2.imread(os.path.join(base, 'images', c + '.png'))
        gt = cv2.imread(os.path.join(base, 'masks', '0', c + '_mask.png'), cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(gt, (config['input_w'], config['input_h']), interpolation=cv2.INTER_NEAREST) > 127
        p = predict(img)
        cv2.imwrite(os.path.join(od, c + '.png'), p.astype(np.uint8) * 255)
        ir = rotate(img, args.angle, tuple(int(v) for v in img.reshape(-1, 3).min(0)), cv2.INTER_LINEAR)
        pb = rotate(predict(ir).astype(np.uint8), -args.angle, 0, cv2.INTER_NEAREST) > 0
        rows.append(dict(case=c, split=sp, dice256=dice(p, g), pred_pixels=int(p.sum()),
                         psi1_convex=P.psi1_convex(p), psi6_cc=P.psi6_cc(p), psi8_rotation=1.0 - dice(p, pb)))
        if (k + 1) % 100 == 0:
            print(f'  {sp} {k + 1}/{len(lst)}', flush=True)
d = pd.DataFrame(rows)
d.to_csv(os.path.join(OUT, 'percase.csv'), index=False)
for sp, g in d.groupby('split'):
    print(f'{sp:<5} {len(g):>4} 張　Dice(256) 平均 {g.dice256.mean():.4f}　Ψ8 中位數 {g.psi8_rotation.median():.4f}')
print(f'→ {OUT}/percase.csv')
