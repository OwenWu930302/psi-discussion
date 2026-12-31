"""
用教授的 failure_diagnostics.py 檢查症狀樹（第 14 節；H-SAM，BUSI，不用顯示卡，用 run_diag_feat_hsam.sh 已存的結果）
1. 錯誤類型：樹的每張影像取它分到的模型的診斷結果 → 失敗張數、missed / delineation / wrong-choice、recall@1、Ψ8 AUROC（與其他模型同一套定義）
2. 分組梯度：症狀分組有沒有意義？
   在對照組上，比較「同症狀的訓練影像」與「不同症狀的訓練影像」對測試影像的梯度方向（failure_diagnostics.py 的 alignment）
   rho(測試分支 i, 訓練分支 j) = 測試分支 i 的影像梯度，與訓練分支 j 的平均梯度的 cos，取平均；> 0 = 加重那組訓練影像會讓這些測試影像的 loss 下降
   score = 對角線平均 − 非對角線平均；> 0 = 同症狀的訓練影像比不同症狀的更有幫助；p = 把訓練影像的症狀標籤隨機打亂 5000 次
   只用來檢查，不用來決定門檻或專家（會用到測試集標註）
輸出：busi/results/gating/tree_loss_BUSI_diag.csv、tree_loss_BUSI_grad.csv；
      psi-weighted-hsam 的 results/analysis/symptom_tree_BUSI_diag.csv（症狀樹 5 個、15 個專家各一列，給 diag_top_BUSI.png 用）
用法（H-SAM 資料夾）：python diag_tree_hsam.py            # 5 個專家
                      python diag_tree_hsam.py --set 15   # 15 個專家（先跑完 run_diag_feat_hsam.sh）；只做第 1 項，輸出 tree_loss_BUSI15_diag.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

H = os.path.expanduser('~/桌面/論文')
ap = argparse.ArgumentParser()
ap.add_argument('--percase', default=f'{H}/psi-discussion/busi/results/gating/tree_loss_BUSI_percase.csv')
ap.add_argument('--rules', default=f'{H}/psi-discussion/busi/results/gating/tree_loss_BUSI.csv')
ap.add_argument('--diag', default=f'{H}/psi-weighted-hsam/results/diagnostics')
ap.add_argument('--code', default=f'{H}/psi-discussion/busi/code')
ap.add_argument('--npz', default='../outputs/diag/busi_HSAM_ctrl_last.npz')
ap.add_argument('--train_ref', default='../outputs/busi_HSAM_base/percase_last.csv')
ap.add_argument('--train_list', default='../data/busi/lists/train_vol.txt')
ap.add_argument('--wlist', default='../psi_lists/wcases_busi_psi8_rotation.csv')
ap.add_argument('--out_dir', default=f'{H}/psi-discussion/busi/results/gating')
ap.add_argument('--set', type=int, default=5, choices=[5, 15])
args = ap.parse_args()
NM = 'tree_loss_BUSI' + ('15' if args.set == 15 else '')
if args.set == 15:
    args.percase, args.rules = (f.replace('tree_loss_BUSI', NM) for f in (args.percase, args.rules))
sys.path.insert(0, args.code)
sys.dont_write_bytecode = True
import failure_diagnostics as fd  # noqa: E402

LEAF = ['small', 'pieces', 'contour', 'rest']
X = {'JEPA': 'psi8w3n_jepaours', 'rotation': 'psi8w3n_tc1', 'elastic': 'psi8w3n_el1', 'Tversky': 'psi8w3n_tversky', 'Boundary': 'psi8w3n_boundary2'}
if args.set == 15:
    X = {f'Ψ{j}+{e}': m.replace('psi8', f'psi{j}') for j in (8, 1, 6) for e, m in X.items()}
rd = lambda p: pd.read_csv(p, encoding='utf-8-sig')
T = rd(args.percase).set_index('case')
rule = rd(args.rules).set_index('rule').loc['train', LEAF]
P = {k: rd(os.path.join(args.diag, f'{m}_last', 'per_case.csv')).set_index('case').loc[T.index] for k, m in {'control': 'ctrl', **X}.items()}


def mix(asg):
    who = T.leaf.map({'control': 'control', **asg})
    return pd.DataFrame([P[w].loc[c, ['dice', 'is_failure', 'gt_rank', 'failure_type', 'gt_max_prob']] for c, w in who.items()], index=T.index)


rows, per = [], {}
for n, asg in [('control', dict.fromkeys(LEAF, 'control')), *((f'all {e}', dict.fromkeys(LEAF, e)) for e in X), ('tree', rule.to_dict())]:
    d = per[n] = mix(asg)
    f = d.is_failure.astype(int).values == 1
    t = d.failure_type[f].value_counts()
    rows.append(dict(model=n, n_failures=int(f.sum()), delineation=int(t.get('delineation', 0)), wrong_choice=int(t.get('wrong-choice', 0)),
                     missed=int(t.get('missed', 0)), recall_at_1=float(np.mean(d.gt_rank[f].astype(float) == 1)),
                     psi8_auroc=fd.auroc(T.psi8_rotation.values, f)))
    if n == 'tree':                                                        # 症狀樹：Ψ 用對照組的預測算（樹就是用它分流）
        lo, hi = fd.auroc_ci(T.psi8_rotation.values, f)
        p1 = T.psi1_convex.fillna(T.psi1_convex.max() + 1).values
        tree = dict(model='symptom_tree_%d' % args.set, **{k: v for k, v in rows[-1].items() if k != 'model'}, psi8_auroc_lo=lo, psi8_auroc_hi=hi,
                    psi1_auroc=fd.auroc(p1, f), psi6_auroc=fd.auroc(T.psi6_cc.values, f))
S = pd.DataFrame(rows)
print('錯誤類型（教授的定義，256×256；psi8_auroc = 對照組的 Ψ8 能不能事先看出失敗）')
print(S.round(3).to_string(index=False))
a, b = per['control'], per['tree']
ch = pd.DataFrame({'leaf': T.leaf, 'control': a.failure_type, 'tree': b.failure_type, 'gt_max_control': a.gt_max_prob, 'gt_max_tree': b.gt_max_prob})[(a.is_failure == 1) | (b.is_failure == 1)]
print('\n失敗影像的前後')
print(ch.round(2).to_string())
os.makedirs(args.out_dir, exist_ok=True)
S.to_csv(os.path.join(args.out_dir, NM + '_diag.csv'), index=False, encoding='utf-8-sig', float_format='%.4f')
F = os.path.join(args.diag, '..', 'analysis', 'symptom_tree_BUSI_diag.csv')
old = rd(F) if os.path.exists(F) else pd.DataFrame(columns=['model'])
Q = pd.concat([old[old.model != tree['model']], pd.DataFrame([tree])], ignore_index=True)
Q = Q.astype({k: int for k in ('n_failures', 'delineation', 'wrong_choice', 'missed')})
Q.sort_values('model', key=lambda s: s.str.split('_').str[-1].astype(int)).to_csv(F, index=False, encoding='utf-8-sig', float_format='%.4f')
if args.set == 15:
    sys.exit(0)

if not os.path.exists(args.npz):
    sys.exit(f'\n找不到 {args.npz}，略過分組梯度')
Z = np.load(args.npz, allow_pickle=True)
if 'grads_flag' not in Z.files:
    sys.exit(f'\n{args.npz} 沒有梯度，略過分組梯度')
flag = set(rd(args.wlist).iloc[:, 0].astype(str))
fl = [c for c in (l.strip('\n') for l in open(args.train_list, encoding='utf-8')) if c in flag]              # 與 diag_npz_hsam.py 相同的順序
gE, gF = Z['grads_eval'].astype(float), Z['grads_flag'].astype(float)
assert len(fl) == len(gF) and list(Z['cases']) and len(gE) == len(T)
B = rd(args.train_ref).set_index('case')
tr = B[B.split == 'train']
c1, ca = tr.psi1_convex.quantile(0.7), tr.pred_pixels.quantile(0.3)
q = tr.loc[fl]
lt = np.select([q.pred_pixels < ca, q.psi6_cc > 0, (q.psi1_convex >= c1) | q.psi1_convex.isna()], LEAF[:3], 'rest')
le = T.leaf.loc[[str(c) for c in Z['cases']]].values
fail = T.control.loc[[str(c) for c in Z['cases']]].values < 0.5
U = gE / (np.linalg.norm(gE, axis=1, keepdims=True) + 1e-12)


def table(lab, mask):
    G = np.stack([gF[lab == k].mean(0) for k in LEAF])
    C = U @ (G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-12)).T
    return np.stack([C[(le == k) & mask].mean(0) if ((le == k) & mask).any() else np.full(4, np.nan) for k in LEAF])


chk = fd.alignment(gE, gF[lt == 'small'])['rho_G']
assert np.allclose(chk[le == 'small'].mean(), table(lt, np.ones(len(le), bool))[0, 0], atol=1e-6)       # 與教授的函式一致
eye = np.eye(4, dtype=bool)


def score(M):
    ok = ~np.isnan(M[:, 0])
    return float(np.mean([M[i, i] - np.mean(M[i][~eye[i]]) for i in range(4) if ok[i]]))


rng, out = np.random.default_rng(0), []
for name, mask in (('all flagged', np.ones(len(le), bool)), ('failures', fail)):
    M = table(lt, mask)
    s = score(M)
    null = np.array([score(table(rng.permutation(lt), mask)) for _ in range(5000)])
    pv = (np.sum(null >= s) + 1) / 5001
    print(f'\n分組梯度（{name}）：列 = 測試分支、欄 = 訓練分支')
    print(pd.DataFrame(M, LEAF, LEAF).round(3).to_string())
    print(f'同症狀 − 不同症狀 = {s:+.4f}，隨機打亂標籤的平均 {null.mean():+.4f}，單尾 p = {pv:.4f}')
    out += [dict(images=name, test_leaf=k, n=int(((le == k) & mask).sum()), **dict(zip([f'train_{x}' for x in LEAF], M[i])), score=s, p=pv) for i, k in enumerate(LEAF)]
pd.DataFrame(out).to_csv(os.path.join(args.out_dir, 'tree_loss_BUSI_grad.csv'), index=False, encoding='utf-8-sig', float_format='%.4f')
print(f'\n→ {args.out_dir}/tree_loss_BUSI_diag.csv、tree_loss_BUSI_grad.csv')
