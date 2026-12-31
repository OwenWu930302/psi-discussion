"""
樹狀分流：每個分支用不同的「Ψ8 加權 + 特徵 loss」專家（預設 H-SAM、BUSI；換資料集或模型只要改參數）
  第 1 關：對照組的 Ψ8（旋轉不穩定）≥ 門檻？ 否 → 用對照組
  第 2 關：依對照組預測的症狀分支（由上往下，第一個符合的）
     small    預測面積 < 訓練集預測面積的第 30 百分位
     pieces   Ψ6 > 0（畫出不只一塊）
     contour  Ψ1 ≥ 門檻（輪廓凹凸）
     rest     以上都不是（只有旋轉不穩定）
  門檻都來自訓練集的預測（最高或最低 30%），不看標註、不看測試集
每個分支交給哪個專家（比較幾種決定方式）
  prior      依 loss 的用途事先指定：small→Tversky、pieces→JEPA、contour→Boundary、rest→旋轉
  train      訓練集：同一分支的訓練影像上平均 Dice 最高的專家（專家看過這些影像，所以差距很小、可能不準）
  cv         測試集 5 折 × 200 次：4 折挑每個分支最好的專家、剩下 1 折打分數 → 「用別的影像挑專家」的誠實估計
  matched    只有 --set 15：每個分支只從「對應的 Ψ」加權的專家裡挑（pieces→Ψ6、contour→Ψ1、small 與 rest→Ψ8），再用訓練集決定哪一種 loss
  best_test  直接用測試集挑（偏樂觀，只能當上限與假設，要在別的資料集驗證）
輸出（--out_dir）：tree_loss_<name>.csv（每種決定方式）、tree_loss_<name>_leaf.csv（分支 × 專家的平均 Dice，看哪個分支需要改進）、tree_loss_<name>_train.csv（同上，訓練集；train 規則用）、tree_loss_<name>_percase.csv
用法（H-SAM 資料夾，不用顯示卡）：python tree_loss_hsam.py            # 5 個 Ψ8 專家
                                  python tree_loss_hsam.py --set 15   # 3 種 Ψ × 5 種 loss（run_hsam_psi16.sh 跑完後），輸出 tree_loss_BUSI15*.csv
"""
import argparse
import os
import sys
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='../outputs')
ap.add_argument('--prefix', default='busi_HSAM_')
ap.add_argument('--name', default='BUSI')
ap.add_argument('--control', default='ctrl')
ap.add_argument('--train_ref', default='base', help='訓練集 Ψ 與面積門檻的來源（產生加權清單的模型）')
ap.add_argument('--control_psi', default='../outputs/diag/psi_ctrl/percase_last.csv', help='對照組的 Ψ（percase_last.csv 沒有 Ψ 時用）')
ap.add_argument('--experts', nargs='+', default=['JEPA=psi8w3n_jepaours', 'rotation=psi8w3n_tc1', 'elastic=psi8w3n_el1', 'Tversky=psi8w3n_tversky', 'Boundary=psi8w3n_boundary2'])
ap.add_argument('--prior', nargs=4, default=['Tversky', 'JEPA', 'Boundary', 'rotation'], help='small pieces contour rest')
ap.add_argument('--set', type=int, default=5, choices=[5, 15])
ap.add_argument('--out_dir', default=os.path.expanduser('~/桌面/論文/psi-discussion/busi/results/gating'))
args = ap.parse_args()
LEAF = ['small', 'pieces', 'contour', 'rest']
PSI = ['psi1_convex', 'psi6_cc', 'psi8_rotation']
if args.set == 15:
    K = {'JEPA': 'jepaours', 'rotation': 'tc1', 'elastic': 'el1', 'Tversky': 'tversky', 'Boundary': 'boundary2'}
    args.experts = [f'Ψ{j}+{n}=psi{j}w3n_{k}' for j in (8, 1, 6) for n, k in K.items()]
    args.prior, args.name = [f'Ψ8+{e}' for e in args.prior], args.name + '15'
X = dict(e.split('=') for e in args.experts)


def rd(p):
    if not os.path.exists(p):
        sys.exit(f'✗ 找不到 {p}')
    return pd.read_csv(p, encoding='utf-8-sig').drop_duplicates('case').set_index('case')


res = lambda m: rd(os.path.join(args.out, args.prefix + m, 'percase_last.csv'))
ctrl, ref = res(args.control), res(args.train_ref)
te, tr = ctrl.index[ctrl.split == 'test'], ref.index[ref.split == 'train']
T = ctrl.loc[te, ['dice', 'pred_pixels']].copy()
src = ctrl if set(PSI) <= set(ctrl.columns) else rd(args.control_psi)
T[PSI] = src.loc[te, PSI]
cut = dict(psi8=ref.loc[tr, 'psi8_rotation'].quantile(0.7), psi1=ref.loc[tr, 'psi1_convex'].quantile(0.7), area=ref.loc[tr, 'pred_pixels'].quantile(0.3))


def leaves(d):
    c = [~(d.psi8_rotation >= cut['psi8']), d.pred_pixels < cut['area'], d.psi6_cc > 0, (d.psi1_convex >= cut['psi1']) | d.psi1_convex.isna()]
    return pd.Series(np.select(c, ['control', *LEAF[:3]], 'rest'), d.index)


L, LT = leaves(T), leaves(ref.loc[tr])
C, hard = T.dice, T.dice < 0.5
R = {e: res(m) for e, m in X.items()}
D = pd.DataFrame({e: r.loc[te, 'dice'] for e, r in R.items()})
print(f'{args.name}：測試集 {len(te)} 張，困難樣本（對照組 < 0.5）{hard.sum()} 張；門檻 Ψ8 ≥ {cut["psi8"]:.4f}、Ψ1 ≥ {cut["psi1"]:.4f}、面積 < {cut["area"]:.0f}')
M = pd.DataFrame([dict(leaf=k, n=int((L == k).sum()), n_hard=int((hard & (L == k)).sum()), n_train=int((LT == k).sum()), control=C[L == k].mean(),
                       **({} if k == 'control' else {e: D.loc[L == k, e].mean() for e in X})) for k in LEAF + ['control']])
print('\n表 1：分支 × 專家（測試集平均 Dice）')
print(M.round(3).to_string(index=False))


def route(asg):
    d = C.copy()
    for k, e in zip(LEAF, asg):
        d[L == k] = D.loc[L == k, e]
    return d


row = lambda n, asg, d: dict(rule=n, **dict(zip(LEAF, asg)), test_dice=d.mean(), delta_vs_control=(d - C).mean(),
                             p_vs_control=wilcoxon(d, C).pvalue if (d - C).abs().max() > 1e-12 else np.nan,
                             hard_dice=d[hard].mean(), hard_rescued=int((d[hard] >= 0.5).sum()), n_below_05=int((d < 0.5).sum()))
rows, per = [row('control', [''] * 4, C)], {}
for e in X:
    rows.append(row(f'all {e}', [e] * 4, route([e] * 4)))
per['prior'] = args.prior
if all(set(tr) <= set(r.index) for r in R.values()):
    TR = pd.DataFrame({e: r.loc[tr, 'dice'] for e, r in R.items()})
    per['train'] = [TR[LT == k].mean().idxmax() for k in LEAF]
    if args.set == 15:
        mt = {'small': 'Ψ8', 'pieces': 'Ψ6', 'contour': 'Ψ1', 'rest': 'Ψ8'}
        per['matched'] = [TR.loc[LT == k, [e for e in X if e.startswith(mt[k])]].mean().idxmax() for k in LEAF]
    print('\n訓練集同一分支的平均 Dice（train 規則用）')
    print(TR.groupby(LT).mean().reindex(LEAF).round(4).to_string())
else:
    print('\n專家沒有訓練集的逐張結果，略過 train 規則')
per['best_test'] = [D[L == k].mean().idxmax() for k in LEAF]
for n, a in per.items():
    rows.append(row(n, a, route(a)))
xs, names = D.values, list(X)
sim, pick = [], {k: {} for k in LEAF}
for s in range(200):
    d = C.values.copy()
    for f in np.array_split(np.random.default_rng(s).permutation(len(te)), 5):
        keep = np.ones(len(te), bool)
        keep[f] = False
        for k in LEAF:
            z = (L == k).values
            if (z & keep).any():
                j = xs[z & keep].mean(axis=0).argmax()
                pick[k][names[j]] = pick[k].get(names[j], 0) + 1
                q = f[z[f]]
                d[q] = xs[q, j]
    sim.append(d.mean())
rows.append(dict(rule='cv', **{k: max(v, key=v.get) if v else '' for k, v in pick.items()}, test_dice=np.mean(sim), delta_vs_control=np.mean(sim) - C.mean()))
rows.append(row('oracle', [''] * 4, C.where(L == 'control', D.max(axis=1))))
S = pd.DataFrame(rows)
for c in ('hard_rescued', 'n_below_05'):
    S[c] = S[c].astype('Int64')
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 50)
print('\n表 2：每個分支交給誰，與結果')
print(S.round(4).to_string(index=False))
part = [[D.loc[L == k, e].sum() for e in X] for k in LEAF]                                   # 每個分支、每個專家的總和
al = np.array([(C[L == 'control'].sum() + sum(v)) / len(C) for v in product(*part)])
print(f'\n全部 {len(al)} 種分配：平均 {al.mean():.4f}、最低 {al.min():.4f}、最高 {al.max():.4f}；' +
      '、'.join(f'{n} 贏過 {np.mean(al < route(a).mean()):.0%}' for n, a in per.items()))
print('cv 每個分支選到的專家：' + '；'.join(f'{k} ' + '、'.join(f'{e} {n / sum(v.values()):.0%}' for e, n in sorted(v.items(), key=lambda t: -t[1])[:3]) for k, v in pick.items() if v))
os.makedirs(args.out_dir, exist_ok=True)
o = os.path.join(args.out_dir, f'tree_loss_{args.name}')
S.to_csv(o + '.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
TM = pd.DataFrame({e: [TR.loc[LT == k, e].mean() for k in LEAF] for e in X}, index=pd.Index(LEAF, name='leaf'))
TM.insert(0, 'n_train', [int((LT == k).sum()) for k in LEAF])
TM.to_csv(o + '_train.csv', encoding='utf-8-sig', float_format='%.4f')
M.to_csv(o + '_leaf.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
pd.DataFrame({'leaf': L, 'hard': np.where(hard, 'yes', 'no'), 'pred_pixels': T.pred_pixels, **{k: T[k] for k in PSI}, 'control': C, **{e: D[e] for e in X},
              **{f'tree_{n}': route(a) for n, a in per.items()}}).to_csv(o + '_percase.csv', index_label='case', encoding='utf-8-sig', float_format='%.4f')
print(f'\n→ {o}.csv、_leaf.csv、_percase.csv')
