"""
教授 failure_diagnostics.py 的 --two-model（routing_theory.pdf 第 D 部分）用的 npz：BUSI 測試集 130 張
  A = U-KAN base2（對照組，last）、B = H-SAM ctrl（對照組，last），預測遮罩都縮到 256×256（最近鄰）
  gts：標註（256×256）；preds_a、preds_b：兩個模型的預測遮罩
  features：psi8（H-SAM ctrl 的 Ψ8，不看標註，取自 gate_simple_BUSI_percase.csv）；cases：影像名稱
  另外程式內建 dJ（兩個模型預測的 Jaccard 距離，不看標註），可直接用在 --bins
用法（hsam 環境，H-SAM 資料夾）：
  python make_two_model_npz.py
  python failure_diagnostics.py --two-model --npz ../outputs/diag/two_model_BUSI.npz --out-dir ../outputs/diag/two_model_dJ \\
      --bins dJ=0.05,0.15 --default B --alpha 0.1 --bound hoeffding --cv 5
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--ukan_pred', default=os.path.expanduser('~/桌面/BUSI/U-KAN/Seg_UKAN/outputs/busi_UKAN_base2/pred_last/val'))
ap.add_argument('--hsam_pred', default='../outputs/busi_HSAM_ctrl/pred_last/test')
ap.add_argument('--busi', default=os.path.expanduser('~/桌面/BUSI/U-KAN/Seg_UKAN/inputs/busi'))
ap.add_argument('--psi', default=os.path.expanduser('~/桌面/論文/psi-discussion/busi/results/gating/gate_simple_BUSI_percase.csv'))
ap.add_argument('--out', default='../outputs/diag/two_model_BUSI.npz')
args = ap.parse_args()
N = 256
P = pd.read_csv(args.psi, encoding='utf-8-sig').set_index('case')
cases = sorted(P.index)


def m256(f):
    a = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    a is not None or exit(f'找不到 {f}')
    return cv2.resize(a, (N, N), interpolation=cv2.INTER_NEAREST) > 127


gts = np.stack([m256(os.path.join(args.busi, 'masks', '0', c + '_mask.png')) for c in cases])
pa = np.stack([m256(os.path.join(args.ukan_pred, c + '.png')) for c in cases])
pb = np.stack([m256(os.path.join(args.hsam_pred, c + '.png')) for c in cases])
dice = lambda p, g: np.array([2 * (x & y).sum() / max(x.sum() + y.sum(), 1) for x, y in zip(p, g)])
print(f'{len(cases)} 張；Dice（256×256）：A = U-KAN base2 {dice(pa, gts).mean():.4f}、B = H-SAM ctrl {dice(pb, gts).mean():.4f}')
os.makedirs(os.path.dirname(args.out), exist_ok=True)
np.savez_compressed(args.out, gts=gts, preds_a=pa, preds_b=pb, cases=np.array(cases),
                    features=P.loc[cases, ['hsam_psi8']].to_numpy(float), feature_names=np.array(['psi8']))
print(f'→ {args.out}')
