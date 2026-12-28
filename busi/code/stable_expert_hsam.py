"""
合用多個 H-SAM（BUSI 測試集 130 張，last）：投票、依分數選專家、選最穩定的專家
  J = psi8w3n_jepaours（基礎模型）、R = psi8w3n_tc1（旋轉專家）、E = psi8w3n_el1（彈性變形專家）；--elastic ctrl_el1 可換彈性專家
  分數（不看標註）：旋轉 = Ψ8（percase_last.csv）、彈性 = score_elastic_hsam.py；都換成「在該模型自己訓練集 517 張中的百分位」再比較
  標記影像（flag）= baseline 的 Ψ8 ≥ 加權清單的最小值（同 prominent）
困難樣本（hard）= 對照組 ctrl 的 Dice < 0.5（14 張）
規則（先固定，不看測試集結果調整）
  vote3        J、R、E 逐像素多數決
  vote3_flag   只有標記影像用 vote3，其他用 J
  vote_combo   5 個組合模型多數決
  vote_psi8    全部 Ψ8 加權模型多數決（平手 = 背景）
  score_expert J 的旋轉或彈性百分位 ≥ 0.7 時，旋轉較高 → R、彈性較高 → E；否則 J
  stable       標記影像：J、R、E 中選「旋轉與彈性百分位平均」最低的；預測是空的不選（全空時用 J）；其他用 J
  random       標記影像從 J、R、E 隨機選的期望值（對照：stable 要比它好，才代表分數有用）
  oracle       標記影像每張都選對（用到標註，只是上限）
偵測失敗：模型不一致 = 兩兩 1 − Dice 的平均，和 Ψ8 比較抓 J 失敗（Dice < 0.5）的 AUROC
輸出（--out_dir）：stable_expert_BUSI.csv（每個規則）、stable_expert_BUSI_percase.csv（逐張）、disagree_auroc_BUSI.csv
用法（H-SAM 資料夾，不用顯示卡）：python stable_expert_hsam.py
"""
import argparse
import os
import sys

import cv2
import h5py
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='../outputs')
ap.add_argument('--data', default='../data/busi')
ap.add_argument('--wlist', default='../psi_lists/wcases_busi_psi8_rotation.csv')
ap.add_argument('--elastic', default='psi8w3n_el1')
ap.add_argument('--out_dir', default=os.path.expanduser('~/桌面/論文/psi-discussion/busi/results/gating'))
args = ap.parse_args()
J, R, E = 'psi8w3n_jepaours', 'psi8w3n_tc1', args.elastic
COMBO = ['psi8w3n_jepael', 'ctrl_jepael', 'psi8w3n_jepaeltv', 'psi8w3n_jepatc', 'psi8w3n_jepatcel']
PSI8 = ['psi8w3n', 'psi8w3n_tc1', 'psi8w3n_el1', 'psi8w3n_jepaours', 'psi8w3n_tversky', 'psi8w3n_boundary2',
        'psi8w3n_jepael', 'psi8w3n_jepaeltv', 'psi8w3n_jepatc', 'psi8w3n_jepatcel']
SUF = '' if E == 'psi8w3n_el1' else f'_{E}'
folder = lambda m: os.path.join(args.out, f'busi_HSAM_{m}')


def rd(m, f='percase_last.csv'):
    p = os.path.join(folder(m), f)
    if not os.path.exists(p):
        sys.exit(f'✗ 找不到 {p}' + ('，請先執行 python score_elastic_hsam.py' if 'elastic' in f else ''))
    return pd.read_csv(p, encoding='utf-8-sig').set_index('case')


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


base = rd('base')
te = base.index[base.split == 'test']
low = rd('ctrl').loc[te, 'dice'] < 0.5                      # 困難樣本：對照組 Dice < 0.5（14 張）
tau = pd.read_csv(args.wlist, encoding='utf-8-sig')['psi8_rotation'].min()
flag = base.loc[te, 'psi8_rotation'] >= tau
print(f'測試集 {len(te)} 張；門檻 Ψ8 ≥ {tau:.4f} → 標記 {flag.sum()} 張；困難樣本 {low.sum()} 張（其中 {(low & flag).sum()} 張被標記）')

# 遮罩、Dice
ms = sorted({J, R, E, *COMBO, *PSI8})
D = pd.DataFrame({m: rd(m).loc[te, 'dice'] for m in ms})
empty = pd.DataFrame({m: rd(m).loc[te, 'pred_pixels'] == 0 for m in (J, R, E)})
GROUP = {'vote3': [J, R, E], 'vote_combo': COMBO, 'vote_psi8': PSI8}
V, dis = {g: [] for g in GROUP}, {g: [] for g in GROUP}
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
    for g, G in GROUP.items():
        V[g].append(dice(np.sum([P[m] for m in G], axis=0) * 2 > len(G), gt))
        dis[g].append(np.mean([1 - dice(P[a], P[b]) for i, a in enumerate(G) for b in G[i + 1:]]))
V, dis = pd.DataFrame(V, index=te), pd.DataFrame(dis, index=te)

# 分數 → 自己訓練集中的百分位
PCT = {}
for m in (J, R, E):
    t, e = rd(m), rd(m, 'elastic_last.csv')
    for k, s in (('rot', t.psi8_rotation), ('ela', e.elastic)):
        tr = np.sort(s[t.index[t.split == 'train']].values)
        x = s[te].values
        PCT[m, k] = (np.searchsorted(tr, x, 'left') + np.searchsorted(tr, x, 'right')) / 2 / len(tr)

pick = lambda ch: pd.Series([D.at[c, m] for c, m in zip(te, ch)], te)
jr, je = PCT[J, 'rot'], PCT[J, 'ela']
ch_score = np.where(np.maximum(jr, je) < 0.7, J, np.where(jr >= je, R, E))
M = pd.DataFrame({m: (PCT[m, 'rot'] + PCT[m, 'ela']) / 2 for m in (J, R, E)}, index=te).mask(empty, np.inf)
ch_stable = np.where(flag, M.idxmin(axis=1), J)                 # 平手或全空時 = J（第一欄）
three = D[[J, R, E]]
RULE = {
    'J (JEPA)': (D[J], None), 'R (rotation)': (D[R], None), 'E (elastic)': (D[E], None),
    'vote3': (V.vote3, None), 'vote3_flag': (D[J].where(~flag, V.vote3), None),
    'vote_combo': (V.vote_combo, None), 'vote_psi8': (V.vote_psi8, None),
    'score_expert': (pick(ch_score), ch_score), 'stable': (pick(ch_stable), ch_stable),
    'random': (D[J].where(~flag, three.mean(axis=1)), None), 'oracle': (D[J].where(~flag, three.max(axis=1)), None),
}
rows = []
for n, (d, ch) in RULE.items():
    x = d - D[J]
    exp = n == 'random'                                           # 期望值，不能算張數
    rows.append(dict(rule=n, test_dice=d.mean(), delta_vs_J=x.mean(), p_vs_J=np.nan if exp or (x.abs() < 1e-12).all() else wilcoxon(d, D[J]).pvalue,
                     hard_dice=d[low].mean(), hard_rescued=np.nan if exp else (d[low] >= 0.5).sum(), n_below_05=np.nan if exp else (d < 0.5).sum(),
                     n_to_R=np.nan if ch is None else (ch == R).sum(), n_to_E=np.nan if ch is None else (ch == E).sum(),
                     n_better=np.nan if exp else (x > 0.01).sum(), n_worse=np.nan if exp else (x < -0.01).sum()))
S = pd.DataFrame(rows)
for c in ('hard_rescued', 'n_below_05', 'n_to_R', 'n_to_E', 'n_better', 'n_worse'):
    S[c] = S[c].astype('Int64')
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 50)
print(f'\n表 1：各規則（E = {E}；n_better / n_worse = 比 J 高 / 低超過 0.01 的張數）')
print(S.round(4).to_string(index=False))

# stable 有沒有比隨機選好：同樣的標記影像，隨機選 10000 次
rng = np.random.default_rng(0)
A = three[flag].values
sim = A[np.arange(len(A))[:, None], rng.integers(0, 3, (len(A), 10000))].sum(axis=0) + D.loc[~flag, J].sum()
obs = RULE['stable'][0].sum()
print(f'\nstable 比隨機選好的程度：贏過 {np.mean(sim < obs):.1%} 的隨機選法（單尾 p = {(np.sum(sim >= obs) + 1) / 10001:.4f}）')

# 模型不一致偵測失敗
fail = (D[J] < 0.5).values


def auc(s, y):
    r = rankdata(s)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


SC = {'psi8 of J': rd(J).loc[te, 'psi8_rotation'].values, 'elastic of J': rd(J, 'elastic_last.csv').loc[te, 'elastic'].values,
      'disagree J,R,E': dis.vote3.values, 'disagree 5 combos': dis.vote_combo.values, 'disagree all psi8': dis.vote_psi8.values}
B = [i for i in (rng.integers(0, len(te), len(te)) for _ in range(2000)) if 0 < fail[i].sum() < len(te)]
ref = np.array([auc(SC['psi8 of J'][i], fail[i]) for i in B])
rows = []
for n, s in SC.items():
    b = np.array([auc(s[i], fail[i]) for i in B])
    rows.append(dict(score=n, n_failures=int(fail.sum()), auroc=auc(s, fail), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5),
                     delta_vs_psi8=auc(s, fail) - auc(SC['psi8 of J'], fail), delta_lo=np.percentile(b - ref, 2.5), delta_hi=np.percentile(b - ref, 97.5)))
U = pd.DataFrame(rows)
print('\n表 2：誰比較會抓 J 的失敗（Dice < 0.5），95% 信賴區間')
print(U.round(3).to_string(index=False))

T = pd.DataFrame({'flag': np.where(flag, 'yes', 'no'), 'hard': np.where(low, 'yes', 'no'), 'J': D[J], 'R': D[R], 'E': D[E],
                  'vote3': V.vote3, 'score_choice': pd.Series(ch_score, te).map({J: 'J', R: 'R', E: 'E'}),
                  'stable_choice': pd.Series(ch_stable, te).map({J: 'J', R: 'R', E: 'E'}), 'best': three.idxmax(axis=1).map({J: 'J', R: 'R', E: 'E'}),
                  'instability_J': M[J], 'instability_R': M[R], 'instability_E': M[E], 'disagree': dis.vote3}, index=te).replace(np.inf, np.nan)
print('\n表 3：困難樣本（instability 越低越穩定，NaN = 預測是空的）')
print(T[low.values].drop(columns=['hard']).round(3).to_string())
os.makedirs(args.out_dir, exist_ok=True)
for t, f, ix in ((S, f'stable_expert_BUSI{SUF}.csv', False), (T, f'stable_expert_BUSI_percase{SUF}.csv', True), (U, f'disagree_auroc_BUSI{SUF}.csv', False)):
    t.to_csv(os.path.join(args.out_dir, f), index=ix, index_label='case' if ix else None, encoding='utf-8-sig', float_format='%.4f')
print(f'\n→ {args.out_dir}/stable_expert_BUSI{SUF}.csv 等 3 個檔案')
