"""
異質化方法比較：用已存好的預測遮罩（不重新推論、不訓練），比較「選一個模型」與「多個模型合起來」
  所有方法推論時都不看標註；標註只在最後評估（Dice 在 256×256 計算，同 compare_UKAN_HSAM_BUSI.csv）
  模型池（預設，找不到的會略過並列出）：
    H-SAM：base、ctrl、psi1w3n、psi6w3n、psi8w3n（last）
    U-KAN：base2、base3、psi1w3n、psi6w3n、psi8w3n（last）、shift（last，psi-discussion）
  方法（門檻都事先定好或只用訓練集定）：
    single_<模型>        單一模型
    vote_all            多數決：一半以上的模型說是腫瘤就是腫瘤
    vote_hsam5          只用 5 個 H-SAM 多數決
    pair_and / pair_or  兩個對照組（H-SAM ctrl、U-KAN base2）取交集 / 聯集
    closest             每張選「最接近多數決結果」的那個模型（和其他模型最一致的那個）
    weighted_vote       每個模型以「和多數決的 Dice」當權重再投票（簡化版 STAPLE）
    agree_gate          兩個對照組彼此的 Dice（一致度）≥ τ_a → 用 H-SAM ctrl；< τ_a → 用 vote_all
                        τ_a = 訓練集一致度的第 30 百分位（最不一致的 30% 才改用多數決）
    oracle              每張挑真正最好的模型（看了標註，只當上限參考）
輸出：<out_dir>/fuse_BUSI_summary.csv、fuse_BUSI_percase.csv
用法（hsam 環境，H-SAM 資料夾）：
  python fuse_eval.py --repo ~/桌面/論文/psi-discussion/busi
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument('--hsam_out', default='../outputs')
ap.add_argument('--ukan_out', default=os.path.expanduser('~/桌面/BUSI/U-KAN/Seg_UKAN/outputs'))
ap.add_argument('--busi', default=os.path.expanduser('~/桌面/BUSI/U-KAN/Seg_UKAN/inputs/busi'))
ap.add_argument('--repo', default=os.path.expanduser('~/桌面/論文/psi-discussion/busi'))
ap.add_argument('--out_dir', default=None, help='預設 <repo>/results/gating')
ap.add_argument('--agree_q', type=float, default=0.3)
args = ap.parse_args()
OUT = args.out_dir or os.path.join(os.path.expanduser(args.repo), 'results', 'gating')
os.makedirs(OUT, exist_ok=True)
N = 256
HO, UO = os.path.expanduser(args.hsam_out), os.path.expanduser(args.ukan_out)
POOL = {f'hsam_{m}': os.path.join(HO, f'busi_HSAM_{m}', 'pred_last') for m in ('base', 'ctrl', 'psi1w3n', 'psi6w3n', 'psi8w3n')}
POOL.update({f'ukan_{m}': os.path.join(UO, f'busi_UKAN_{m}', 'pred_last') for m in ('base2', 'base3', 'psi1w3n', 'psi6w3n', 'psi8w3n', 'shift')})
SUB = {'train': {'hsam': 'train', 'ukan': 'train'}, 'test': {'hsam': 'test', 'ukan': 'val'}}
CTRL_H, CTRL_U = 'hsam_ctrl', 'ukan_base2'

te = [l.strip() for l in open(os.path.join(HO, '..', 'data', 'busi', 'lists', 'test_vol.txt')) if l.strip()]
tr = [l.strip() for l in open(os.path.join(HO, '..', 'data', 'busi', 'lists', 'train_vol.txt')) if l.strip()]


def path(m, sp, c):
    return os.path.join(POOL[m], SUB[sp][m.split('_')[0]], c + '.png')


avail = [m for m in POOL if all(os.path.exists(path(m, 'test', c)) for c in te)]
for m in POOL:
    print(('✓ ' if m in avail else '✗ 略過（測試集遮罩不完整）') + f'{m}：{os.path.join(POOL[m], SUB["test"][m.split("_")[0]])}')
assert CTRL_H in avail and CTRL_U in avail, '兩個對照組的遮罩必須都在'


def load(m, sp, c):
    a = cv2.imread(path(m, sp, c), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(a, (N, N), interpolation=cv2.INTER_NEAREST) > 127


def gt(c):
    g = cv2.imread(os.path.join(args.busi, 'masks', '0', c + '_mask.png'), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(g, (N, N), interpolation=cv2.INTER_NEAREST) > 127


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


# τ_a：只用訓練集（兩個對照組在訓練影像上的一致度）
ok_tr = all(os.path.exists(path(m, 'train', c)) for m in (CTRL_H, CTRL_U) for c in tr)
if ok_tr:
    agree_tr = np.array([dice(load(CTRL_H, 'train', c), load(CTRL_U, 'train', c)) for c in tr])
    tau_a = float(np.quantile(agree_tr, args.agree_q))
    print(f'一致度門檻 τ_a = 訓練集第 {args.agree_q:.0%} 百分位 = {tau_a:.4f}（訓練集一致度中位數 {np.median(agree_tr):.4f}）')
else:
    tau_a = np.nan
    print('✗ 對照組沒有訓練集遮罩，agree_gate 略過')

rows = []
for c in te:
    g = gt(c)
    P = {m: load(m, 'test', c) for m in avail}
    r = {'case': c}
    for m in avail:
        r[f'single_{m}'] = dice(P[m], g)
    stack = np.stack([P[m] for m in avail]).astype(float)
    vote = stack.mean(0) >= 0.5
    hs = [m for m in avail if m.startswith('hsam')]
    vote_h = np.stack([P[m] for m in hs]).astype(float).mean(0) >= 0.5
    w = np.array([dice(P[m], vote) for m in avail])
    wv = (stack * w[:, None, None]).sum(0) / max(w.sum(), 1e-9) >= 0.5
    best = avail[int(np.argmax(w))]
    a = dice(P[CTRL_H], P[CTRL_U])
    r.update(vote_all=dice(vote, g), vote_hsam5=dice(vote_h, g),
             pair_and=dice(P[CTRL_H] & P[CTRL_U], g), pair_or=dice(P[CTRL_H] | P[CTRL_U], g),
             closest=dice(P[best], g), weighted_vote=dice(wv, g), agreement=a, closest_model=best)
    if ok_tr:
        r['agree_gate'] = r[f'single_{CTRL_H}'] if a >= tau_a else r['vote_all']
    r['oracle'] = max(r[f'single_{m}'] for m in avail)
    rows.append(r)
T = pd.DataFrame(rows).set_index('case')
T.to_csv(os.path.join(OUT, 'fuse_BUSI_percase.csv'), encoding='utf-8-sig', float_format='%.4f')

ref = T[f'single_{CTRL_H}']
meth = [c for c in T.columns if c not in ('agreement', 'closest_model')]
S = []
for m in meth:
    d = T[m] - ref
    p = wilcoxon(T[m], ref).pvalue if (d.abs() > 1e-12).any() else np.nan
    nm = len(avail) if m in ('vote_all', 'weighted_vote', 'closest', 'oracle') else len(hs) if m == 'vote_hsam5' else 2 if m.startswith('pair') or m == 'agree_gate' else 1
    S.append(dict(method=m, n_models=nm,
                  mean_dice=T[m].mean(), median_dice=T[m].median(), n_below_05=int((T[m] < 0.5).sum()),
                  n_below_01=int((T[m] < 0.1).sum()), delta_vs_hsam_ctrl=d.mean(), p_vs_hsam_ctrl=p,
                  n_better=int((d > 1e-9).sum()), n_worse=int((d < -1e-9).sum())))
S = pd.DataFrame(S).sort_values('mean_dice', ascending=False)
S.to_csv(os.path.join(OUT, 'fuse_BUSI_summary.csv'), index=False, encoding='utf-8-sig', float_format='%.4f')
pd.set_option('display.width', 200)
print(S.round(4).to_string(index=False))
if ok_tr:
    print(f'agree_gate：測試集一致度 < τ_a 的有 {int((T.agreement < tau_a).sum())} 張改用多數決')
print(f'→ {OUT}/fuse_BUSI_summary.csv、fuse_BUSI_percase.csv')
