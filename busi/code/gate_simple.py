"""
最簡單的 Ψ8 門檻換模型：只看 H-SAM 的 Ψ8
  規則：H-SAM ctrl 的 Ψ8 > τ（或預測是空的）→ 改用 U-KAN base2；否則用 H-SAM ctrl
  τ = H-SAM ctrl 在訓練集 517 張的 Ψ8 第 q 分位數；q = 0.5、0.6、0.7、0.8、0.9（0.7 = 加權清單「前 30%」的定義）
  Ψ8 = 影像轉 15° 再預測、轉回後與原預測的 1 − Dice（不看標註）
  標註只在最後評估：Dice 在 256×256 計算（同 compare_UKAN_HSAM_BUSI.csv）
輸入：--hsam = predict_hsam.py --psi 的輸出資料夾（percase_last.csv、pred_last/test）
      --ukan_pred = U-KAN base2 的測試集預測遮罩（outputs/busi_UKAN_base2/pred_last/val）
輸出（--out_dir，預設 psi-discussion/busi/results/gating）：
  gate_simple_BUSI_summary.csv：只用 H-SAM、只用 U-KAN、每個 q 的結果（τ、換了幾張、平均 Dice、p…）
  gate_simple_BUSI_percase.csv：測試集每張的 H-SAM Ψ8、兩個模型的 Dice、每個 q 是否換成 U-KAN
  gate_simple_BUSI.png：左 = H-SAM 的 Ψ8 vs「換成 U-KAN 會變多少」；右 = 每個 q 的平均 Dice
用法（hsam 環境，H-SAM 資料夾）：
  python gate_simple.py --hsam ../outputs/gate/hsam_ctrl_last
"""
import argparse
import os

import cv2
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--hsam', required=True)
ap.add_argument('--ukan_pred', default=os.path.expanduser('~/桌面/BUSI/U-KAN/Seg_UKAN/outputs/busi_UKAN_base2/pred_last/val'))
ap.add_argument('--busi', default=os.path.expanduser('~/桌面/BUSI/U-KAN/Seg_UKAN/inputs/busi'))
ap.add_argument('--out_dir', default=os.path.expanduser('~/桌面/論文/psi-discussion/busi/results/gating'))
args = ap.parse_args()
QS = (0.5, 0.6, 0.7, 0.8, 0.9)
N = 256
H = pd.read_csv(os.path.join(args.hsam, 'percase_last.csv'), encoding='utf-8-sig').set_index('case')
'psi8_rotation' in H or exit('percase_last.csv 沒有 psi8_rotation（要用 predict_hsam.py --psi）')
tr, te = H.index[H.split == 'train'], sorted(H.index[H.split == 'test'])
print(f'H-SAM：訓練集 {len(tr)} 張（定門檻）、測試集 {len(te)} 張')


def m256(f):
    a = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    a is not None or exit(f'找不到 {f}')
    return cv2.resize(a, (N, N), interpolation=cv2.INTER_NEAREST) > 127


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


T = pd.DataFrame(index=pd.Index(te, name='case'))
T['hsam_psi8'] = H.loc[te, 'psi8_rotation']
T['hsam_empty'] = (H.loc[te, 'pred_pixels'] == 0).astype(int)
g = {c: m256(os.path.join(args.busi, 'masks', '0', c + '_mask.png')) for c in te}
T['hsam_dice'] = [dice(m256(os.path.join(args.hsam, 'pred_last', 'test', c + '.png')), g[c]) for c in te]
T['ukan_dice'] = [dice(m256(os.path.join(args.ukan_pred, c + '.png')), g[c]) for c in te]
T['ukan_minus_hsam'] = T.ukan_dice - T.hsam_dice

rows = []


def row(name, q, tau, d, n_sw):
    diff = d - T.hsam_dice
    p = wilcoxon(d, T.hsam_dice).pvalue if (diff.abs() > 1e-12).any() else np.nan
    rows.append(dict(strategy=name, quantile=q, tau=tau, train_above=int((H.loc[tr, 'psi8_rotation'] > tau).sum()) if tau == tau else np.nan,
                     n_test=len(d), n_use_ukan=int(n_sw), n_better=int((diff > 1e-9).sum()), n_worse=int((diff < -1e-9).sum()),
                     mean_dice=d.mean(), median_dice=d.median(), n_below_05=int((d < 0.5).sum()),
                     delta_vs_hsam=diff.mean(), p_vs_hsam=p))


row('always_hsam', np.nan, np.nan, T.hsam_dice, 0)
row('always_ukan', np.nan, np.nan, T.ukan_dice, len(T))
taus = {}
for q in QS:
    tau = float(H.loc[tr, 'psi8_rotation'].quantile(q))
    taus[q] = tau
    sw = (T.hsam_psi8 > tau) | (T.hsam_empty == 1)
    T[f'use_ukan_q{int(q * 100)}'] = sw.astype(int)
    row('psi8_gate_simple', q, tau, pd.Series(np.where(sw, T.ukan_dice, T.hsam_dice), T.index), sw.sum())
S = pd.DataFrame(rows)
os.makedirs(args.out_dir, exist_ok=True)
S.to_csv(os.path.join(args.out_dir, 'gate_simple_BUSI_summary.csv'), index=False, encoding='utf-8-sig', float_format='%.4f')
T.to_csv(os.path.join(args.out_dir, 'gate_simple_BUSI_percase.csv'), encoding='utf-8-sig', float_format='%.4f')

C_U, C_H = '#257de0', '#f47230'
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={'width_ratios': [1.3, 1]})
x = T.hsam_psi8.clip(lower=5e-3)
d = T.ukan_minus_hsam
col = np.where(d > 1e-9, C_U, np.where(d < -1e-9, C_H, '#9a9a9a'))
a1.scatter(x, d, s=20, c=col, edgecolor='white', linewidth=0.8, zorder=3)
a1.axhline(0, color=INK2, lw=1)
t7 = taus[0.7]
a1.axvspan(t7, 1.2, color=C_U, alpha=0.07, lw=0)
for q, tau in taus.items():
    a1.axvline(tau, color=INK2, lw=1.4 if q == 0.7 else 0.6, ls='--' if q == 0.7 else ':', zorder=2)
a1.text(t7 * 1.04, 0.97, f'τ (70%) = {t7:.3f}\nright = switch to U-KAN', va='top', fontsize=8, color=INK2,
        transform=a1.get_xaxis_transform())
a1.text(0.01, 0.03, 'blue = U-KAN better, orange = H-SAM better (by GT)', transform=a1.transAxes, fontsize=8, color=INK2)
a1.set_xscale('log')
a1.set_xlim(5e-3, 1.2)
a1.set_ylim(-1.05, 1.05)
a1.set_xlabel('H-SAM Ψ8 (dotted: τ at 50/60/80/90%)')
a1.set_ylabel('U-KAN Dice − H-SAM Dice')
sw = T[f'use_ukan_q70'] == 1
a1.set_title(f'Switched at 70%: {int(sw.sum())} images, U-KAN better {int((d[sw] > 1e-9).sum())}, worse {int((d[sw] < -1e-9).sum())}',
             fontsize=10, color=INK, loc='left')
g7 = S[S.strategy == 'psi8_gate_simple']
a2.plot(g7['quantile'] * 100, g7.mean_dice, color=C_U, marker='o', lw=1.5, zorder=3, label='Ψ8 threshold → U-KAN')
for _, r in g7.iterrows():
    a2.text(r['quantile'] * 100, r.mean_dice + 0.0015, f'{r.mean_dice:.4f}\n({int(r.n_use_ukan)} switched)', ha='center', va='bottom', fontsize=7.5, color=INK2)
hs, uk = S.mean_dice.iloc[0], S.mean_dice.iloc[1]
a2.axhline(hs, color=C_H, lw=1.2, ls='--', label=f'H-SAM ctrl only {hs:.4f}')
a2.axhline(uk, color=INK2, lw=1, ls=':', label=f'U-KAN base2 only {uk:.4f}')
a2.set_xticks([50, 60, 70, 80, 90])
a2.set_xlabel('τ = percentile of H-SAM training-set Ψ8')
a2.set_ylabel('mean Dice (130 test images)')
a2.set_ylim(min(uk, g7.mean_dice.min()) - 0.01, max(hs, g7.mean_dice.max()) + 0.012)
a2.legend(frameon=False, loc='lower right', fontsize=8)
a2.set_title('Every threshold is below H-SAM alone' if (g7.mean_dice < hs).all() else 'Mean Dice by threshold', fontsize=10, color=INK, loc='left')
for ax in (a1, a2):
    ax.grid(color=GRID, lw=0.6, zorder=0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(args.out_dir, 'gate_simple_BUSI.png'), dpi=150, facecolor='white')
pd.set_option('display.width', 200)
print(S.round(4).to_string(index=False))
print(f'→ {args.out_dir}/gate_simple_BUSI_summary.csv、gate_simple_BUSI_percase.csv、gate_simple_BUSI.png')
