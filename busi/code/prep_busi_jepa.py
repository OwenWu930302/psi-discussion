"""
把 BUSI 轉成教授 jepa_expert_pipeline.py 需要的 .npz（切分與 U-KAN、H-SAM 完全相同的測試集 130 張）
  來源：<busi>/images/<名稱>.png、<busi>/masks/0/<名稱>_mask.png（U-KAN 的 inputs/busi，647 張）
  測試集：影像名稱排序 → train_test_split(test_size=0.2, random_state=2981) → 訓練 517 / 測試 130（同 U-KAN、H-SAM）
  驗證集：教授的流程需要另外的驗證集（D1 選門檻、D2 驗證增益），從訓練 517 張再切 20%：
          train_test_split(訓練 517, test_size=0.2, random_state=2981) → 訓練 413 / 驗證 104；測試集不動
  影像：灰階 /255 → [0, 1]，縮到 256×256（INTER_AREA）；標註 > 127 → 1，縮放用最近鄰
輸出：train_x/y、val_x/y、test_x/y（float32，(N, 256, 256)），train_ids、val_ids、test_ids（影像名稱）
用法：python prep_busi_jepa.py <Seg_UKAN/inputs/busi> busi_jepa.npz
"""
import glob
import os
import sys

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

if len(sys.argv) != 3:
    sys.exit(__doc__)
SRC, OUT = sys.argv[1], sys.argv[2]
S = 256
ids = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(SRC, 'images', '*.png')))
if len(ids) != 647:
    sys.exit(f'預期 647 張，找到 {len(ids)} 張：請確認第一個參數是 inputs/busi')
tr, te = train_test_split(ids, test_size=0.2, random_state=2981)          # 與 U-KAN train.py、H-SAM 相同
tr2, va = train_test_split(tr, test_size=0.2, random_state=2981)         # 驗證集只從訓練集切


def load(lst):
    X, Y = [], []
    for i in lst:
        img = cv2.imread(os.path.join(SRC, 'images', i + '.png'), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(os.path.join(SRC, 'masks', '0', i + '_mask.png'), cv2.IMREAD_GRAYSCALE)
        if img is None or gt is None or img.shape != gt.shape:
            sys.exit(f'✗ {i}：影像或遮罩讀取失敗或大小不同')
        X.append(cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)
        Y.append((cv2.resize(gt, (S, S), interpolation=cv2.INTER_NEAREST) > 127).astype(np.float32))
    return np.stack(X), np.stack(Y)


out = {}
for name, lst in (('train', tr2), ('val', va), ('test', te)):
    out[f'{name}_x'], out[f'{name}_y'] = load(lst)
    out[f'{name}_ids'] = np.array(lst)
    print(f'{name}: {len(lst)} 張，腫瘤像素平均 {out[f"{name}_y"].mean():.3f}')
np.savez_compressed(OUT, **out)
print(f'→ {OUT}')
