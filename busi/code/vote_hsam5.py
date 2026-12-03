"""
5 個 H-SAM 模型多數決（BUSI 測試集 130 張）
  模型：base（官方 loss）、ctrl（逐張 loss、權重 1，對照組）、psi1w3n、psi6w3n、psi8w3n（Ψ 加權清單 × 3），皆為 last
  做法：每張影像，5 個模型各自的預測遮罩縮到 256×256（最近鄰）；每個像素有 3 個以上的模型判為腫瘤 → 腫瘤，否則背景
        不需要門檻、不需要訓練，推論時不看標註；標註只在最後評估（Dice 在 256×256 計算，同 compare_UKAN_HSAM_BUSI.csv）
  參考：集成（ensemble）可降低單一模型設定的影響——Kamnitsas et al., EMMA, MICCAI 2017 BrainLes（arXiv 1711.01468）；
        EMMA 是平均各模型的機率再取最大類別，這裡用的是較簡單的遮罩多數決
輸出（--out_dir，預設 psi-discussion/busi/results/ensemble）：
  vote_hsam5_BUSI_percase.csv：每張一列：5 個模型與多數決的 Dice
  vote_hsam5_BUSI_summary.csv：每個模型與多數決一列：平均 / 中位數 Dice、< 0.5 張數、和對照組 ctrl 的差、p、變好 / 變差張數
用法（hsam 環境，H-SAM 資料夾）：python vote_hsam5.py
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument('--hsam_out', default='../outputs')
ap.add_argument('--busi', default=os.path.expanduser('~/桌面/BUSI/U-KAN/Seg_UKAN/inputs/busi'))
ap.add_argument('--out_dir', default=os.path.expanduser('~/桌面/論文/psi-discussion/busi/results/ensemble'))
args = ap.parse_args()
MODELS = ('ctrl', 'base', 'psi1w3n', 'psi6w3n', 'psi8w3n')
N = 256
te = [l.strip() for l in open(os.path.join(args.hsam_out, '..', 'data', 'busi', 'lists', 'test_vol.txt')) if l.strip()]


def m256(f):
    a = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    a is not None or exit(f'找不到 {f}')
    return cv2.resize(a, (N, N), interpolation=cv2.INTER_NEAREST) > 127


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


rows = []
for c in te:
    g = m256(os.path.join(args.busi, 'masks', '0', c + '_mask.png'))
    P = {m: m256(os.path.join(args.hsam_out, f'busi_HSAM_{m}', 'pred_last', 'test', c + '.png')) for m in MODELS}
    vote = np.stack([P[m] for m in MODELS]).sum(0) >= 3                       # 5 票中 3 票以上
    rows.append(dict(case=c, **{f'hsam_{m}': dice(P[m], g) for m in MODELS}, vote_hsam5=dice(vote, g)))
T = pd.DataFrame(rows).set_index('case')
os.makedirs(args.out_dir, exist_ok=True)
T.to_csv(os.path.join(args.out_dir, 'vote_hsam5_BUSI_percase.csv'), encoding='utf-8-sig', float_format='%.4f')
ref = T.hsam_ctrl
S = []
for col in T.columns:
    d = T[col] - ref
    p = wilcoxon(T[col], ref).pvalue if (d.abs() > 1e-12).any() else np.nan
    S.append(dict(model=col, n_test=len(T), mean_dice=T[col].mean(), median_dice=T[col].median(),
                  n_below_05=int((T[col] < 0.5).sum()), delta_vs_hsam_ctrl=d.mean(), p_vs_hsam_ctrl=p,
                  n_better=int((d > 1e-9).sum()), n_worse=int((d < -1e-9).sum())))
S = pd.DataFrame(S)
S.to_csv(os.path.join(args.out_dir, 'vote_hsam5_BUSI_summary.csv'), index=False, encoding='utf-8-sig', float_format='%.4f')
pd.set_option('display.width', 200)
print(S.round(4).to_string(index=False))
print(f'→ {args.out_dir}/vote_hsam5_BUSI_percase.csv、vote_hsam5_BUSI_summary.csv')
