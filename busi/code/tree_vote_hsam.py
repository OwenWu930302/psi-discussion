"""
加權 + 門檻（樹狀）與投票（H-SAM，BUSI 測試集 130 張，last）
  想法：Ψ 加權的專家對困難影像較好、對一般影像較差 → 一般影像用對照組 ctrl，Ψ 超過門檻的影像才交給對應的專家
  專家：plain = psi1w3n / psi6w3n / psi8w3n；tc1 = 加上旋轉一致性的 psi1w3n_tc1 / psi6w3n_tc1 / psi8w3n_tc1（三個 Ψ 都是這個版本最好）
  門檻：與加權清單相同（Ψ1 ≥ 清單最小值、Ψ6 > 0、Ψ8 ≥ 清單最小值），用 ctrl 自己的預測算 Ψ，不看標註；--score base 改用 baseline 的 Ψ
規則（先固定，不看測試集結果調整）
  gate_psi1 / gate_psi6 / gate_psi8  只用一個門檻：超過 → 該 Ψ 的專家，否則 ctrl
  tree         依序檢查 Ψ8 → Ψ1 → Ψ6（訓練集 AUC 由高到低：0.838、0.792、0.561），第一個超過的交給該專家，都沒超過用 ctrl
  tree_random  同樣的影像，隨機交給三個專家之一的期望值（tree 要比它好，才代表「依 Ψ 分專家」有用）
  vote         三個專家逐像素多數決；vote_flag：只有超過任一門檻的影像才投票，其他用 ctrl
  oracle       超過任一門檻的影像，從 ctrl 與三個專家選最好的（用到標註，只是上限）
  vote_6 = 兩組共 6 個專家投票；vote_psi8 = 10 個 Ψ8 加權模型投票（同 stable_expert_hsam.py）；平手 = 背景
困難樣本 = 對照組 ctrl 的 Dice < 0.5（14 張）
輸出：busi/results/gating/tree_vote_BUSI.csv（每個規則）、tree_vote_BUSI_percase.csv（逐張）；--score base 的檔名加 _base
用法（H-SAM 資料夾，不用顯示卡）：python tree_vote_hsam.py [--score base]
"""
import argparse
import os
import sys

import cv2
import h5py
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='../outputs')
ap.add_argument('--data', default='../data/busi')
ap.add_argument('--psi_lists', default='../psi_lists')
ap.add_argument('--score', default='ctrl', choices=['ctrl', 'base'])
ap.add_argument('--out_dir', default=os.path.expanduser('~/桌面/論文/psi-discussion/busi/results/gating'))
args = ap.parse_args()
KEYS = {'psi8': 'psi8_rotation', 'psi1': 'psi1_convex', 'psi6': 'psi6_cc'}      # 順序 = 樹的順序
FAM = {'plain': {k: f'{k}w3n' for k in KEYS}, 'tc1': {k: f'{k}w3n_tc1' for k in KEYS}}
PSI8 = ['psi8w3n', 'psi8w3n_tc1', 'psi8w3n_el1', 'psi8w3n_jepaours', 'psi8w3n_tversky', 'psi8w3n_boundary2',
        'psi8w3n_jepael', 'psi8w3n_jepaeltv', 'psi8w3n_jepatc', 'psi8w3n_jepatcel']
folder = lambda m: os.path.join(args.out, f'busi_HSAM_{m}')


def rd(p):
    if not os.path.exists(p):
        sys.exit(f'✗ 找不到 {p}')
    return pd.read_csv(p, encoding='utf-8-sig').set_index('case')


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


ctrl = rd(os.path.join(folder('ctrl'), 'percase_last.csv'))
te = ctrl.index[ctrl.split == 'test']
sc = rd(os.path.join(folder(args.score), 'percase_last.csv'))
if not set(KEYS.values()) <= set(sc.columns):                                # 舊模型的逐張結果沒有 Ψ：用診斷時重算的
    sc = rd(os.path.join(args.out, 'diag', f'psi_{args.score}', 'percase_last.csv'))
sc = sc.loc[te]
F = {}
for k, c in KEYS.items():
    tau = 0.0 if k == 'psi6' else pd.read_csv(os.path.join(args.psi_lists, f'wcases_busi_{c}.csv'), encoding='utf-8-sig')[c].min() - 1e-7
    F[k] = (sc[c] > tau) | (sc[c].isna() if k == 'psi1' else False)          # 沒有預測時 Ψ1 算不出來 → 當成超過
F = pd.DataFrame(F)
any_ = F.any(axis=1)
hard = ctrl.loc[te, 'dice'] < 0.5
print(f'Ψ 來自 {args.score}；測試集 {len(te)} 張，困難樣本（ctrl < 0.5）{hard.sum()} 張')
print('超過門檻：' + '、'.join(f'{k} {F[k].sum()} 張（困難 {(F[k] & hard).sum()}）' for k in KEYS) + f'、任一 {any_.sum()} 張（困難 {(any_ & hard).sum()}）')

E6 = [m for f in FAM.values() for m in f.values()]
ms = sorted({'ctrl', *E6, *PSI8})
D = pd.DataFrame({m: rd(os.path.join(folder(m), 'percase_last.csv')).loc[te, 'dice'] for m in ms})
G = {'plain': list(FAM['plain'].values()), 'tc1': list(FAM['tc1'].values()), 'vote_6': E6, 'vote_psi8': PSI8}
V = {g: [] for g in G}
for c in te:
    with h5py.File(os.path.join(args.data, 'vol', c + '.npy.h5'), 'r') as h:
        gt = h['label'][0] > 0
    P = {}
    for m in ms:
        a = cv2.imread(os.path.join(folder(m), 'pred_last', 'test', c + '.png'), 0)
        if a is None or a.shape != gt.shape:
            sys.exit(f'✗ {m} 的遮罩有問題：{c}')
        P[m] = a > 127
        if abs(dice(P[m], gt) - D.at[c, m]) > 1e-3:
            sys.exit(f'✗ {m} 的遮罩和 percase_last.csv 不一致：{c}')
    for g, L in G.items():
        V[g].append(dice(np.sum([P[m] for m in L], axis=0) * 2 > len(L), gt))
V = pd.DataFrame(V, index=te)

first = pd.Series([next((k for k in KEYS if F.at[c, k]), '') for c in te], te)
R, rng = {'ctrl': D.ctrl}, np.random.default_rng(0)
for f, X in FAM.items():
    L = list(X.values())
    for k in KEYS:
        R[f'{X[k]}'] = D[X[k]]
    for k in KEYS:
        R[f'{f}: gate_{k}'] = D.ctrl.where(~F[k], D[X[k]])
    R[f'{f}: tree'] = pd.Series([D.at[c, X[first[c]]] if first[c] else D.at[c, 'ctrl'] for c in te], te)
    R[f'{f}: tree_random'] = D.ctrl.where(~any_, D[L].mean(axis=1))
    R[f'{f}: vote'] = V[f]
    R[f'{f}: vote_flag'] = D.ctrl.where(~any_, V[f])
    R[f'{f}: oracle'] = D.ctrl.where(~any_, D[['ctrl', *L]].max(axis=1))
    A = D.loc[any_, L].values
    sim = A[np.arange(len(A))[:, None], rng.integers(0, 3, (len(A), 10000))].sum(axis=0) + D.loc[~any_, 'ctrl'].sum()
    print(f'{f}：tree 贏過 {np.mean(sim < R[f"{f}: tree"].sum()):.1%} 的隨機分配（單尾 p = {(np.sum(sim >= R[f"{f}: tree"].sum()) + 1) / 10001:.4f}）')
R['vote_6'], R['vote_psi8'] = V.vote_6, V.vote_psi8
best = D['psi8w3n_tc1']
p = lambda a, b: np.nan if ((a - b).abs() < 1e-12).all() else wilcoxon(a, b).pvalue
rows = []
for n, d in R.items():
    e = n.endswith('random')                                                 # 期望值，不能算張數
    rows.append(dict(rule=n, test_dice=d.mean(), delta_vs_ctrl=(d - D.ctrl).mean(), p_vs_ctrl=np.nan if e else p(d, D.ctrl),
                     delta_vs_psi8tc1=(d - best).mean(), p_vs_psi8tc1=np.nan if e else p(d, best), hard_dice=d[hard].mean(),
                     hard_rescued=pd.NA if e else int((d[hard] >= 0.5).sum()), n_below_05=pd.NA if e else int((d < 0.5).sum())))
S = pd.DataFrame(rows)
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 50)
print(S.round(4).to_string(index=False))
T = pd.DataFrame({'hard': np.where(hard, 'yes', 'no'), 'route': first.replace('', 'ctrl'), **{c: sc[c] for c in KEYS.values()}, 'ctrl': D.ctrl,
                  **{m: D[m] for m in E6}, 'tree_plain': R['plain: tree'], 'tree_tc1': R['tc1: tree'], 'vote_tc1': V.tc1, 'vote_6': V.vote_6, 'vote_psi8': V.vote_psi8}, index=te)
print('\n困難樣本：')
print(T[hard.values][['route', 'ctrl', 'tree_plain', 'tree_tc1', 'vote_tc1', 'vote_6', 'vote_psi8']].round(3).to_string())
os.makedirs(args.out_dir, exist_ok=True)
suf = '' if args.score == 'ctrl' else '_base'
S.to_csv(os.path.join(args.out_dir, f'tree_vote_BUSI{suf}.csv'), index=False, encoding='utf-8-sig', float_format='%.4f')
T.to_csv(os.path.join(args.out_dir, f'tree_vote_BUSI_percase{suf}.csv'), index_label='case', encoding='utf-8-sig', float_format='%.4f')
print(f'\n→ {args.out_dir}/tree_vote_BUSI{suf}.csv、tree_vote_BUSI_percase{suf}.csv')
