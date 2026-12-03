"""
U-KAN、H-SAM 各模型與「Ψ8 門檻換模型」的平均 Dice 長條圖（BUSI 測試集 130 張，last，Dice 在 256×256 計算）
  U-KAN：base2（對照組）、base3、psi1w3n、psi6w3n、psi8w3n（psi-weighted-ukan/results/percase）
  H-SAM：ctrl（對照組）、base、psi1w3n、psi6w3n、psi8w3n（psi-weighted-hsam/results/percase，dice256）
  Ψ8 門檻換模型：H-SAM ctrl 的 Ψ8 > τ（訓練集第 50–90 百分位）→ 用 U-KAN base2（本資料夾第 10 節，results/gating）
  5 個 H-SAM 多數決：本資料夾第 10.2 節（results/ensemble）
  p：與 H-SAM 對照組的 Wilcoxon 配對檢定
輸出：busi/results/analysis/models_overview_BUSI.csv、models_overview_BUSI.png
用法（psi-discussion 根目錄）：python busi/code/models_overview.py --hsam_repo ../psi-weighted-hsam --ukan_repo ../psi-weighted-ukan
"""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--disc', default='.', help='psi-discussion 根目錄')
ap.add_argument('--hsam_repo', default='../psi-weighted-hsam')
ap.add_argument('--ukan_repo', default='../psi-weighted-ukan')
args = ap.parse_args()
rd = lambda f: pd.read_csv(f, encoding='utf-8-sig').set_index('case')
hc = rd(os.path.join(args.hsam_repo, 'results', 'percase', 'busi_HSAM_ctrl_last.csv'))
te = hc.index[hc.split == 'test']
ref = hc.loc[te, 'dice256']
rows = []


def add(fam, model, d, p=None, note=''):
    diff = d - ref
    if p is None:
        p = wilcoxon(d, ref).pvalue if (diff.abs() > 1e-12).any() else np.nan
    rows.append(dict(family=fam, model=model, control='yes' if model in ('base2', 'ctrl') else 'no', note=note, n_test=len(d),
                     mean_dice=d.mean(), n_below_05=int((d < 0.5).sum()), delta_vs_hsam_ctrl=diff.mean(), p_vs_hsam_ctrl=p))


for m in ('base2', 'base3', 'psi1w3n', 'psi6w3n', 'psi8w3n'):
    u = rd(os.path.join(args.ukan_repo, 'results', 'percase', f'busi_UKAN_{m}_last.csv'))
    assert set(u.index[u.split == 'val']) == set(te), '測試集不同'
    add('U-KAN', m, u.dice.reindex(te))
for m in ('ctrl', 'base', 'psi1w3n', 'psi6w3n', 'psi8w3n'):
    add('H-SAM', m, rd(os.path.join(args.hsam_repo, 'results', 'percase', f'busi_HSAM_{m}_last.csv')).dice256.reindex(te))
G = pd.read_csv(os.path.join(args.disc, 'busi', 'results', 'gating', 'gate_simple_BUSI_summary.csv'), encoding='utf-8-sig')
for _, r in G[G.strategy == 'psi8_gate_simple'].iterrows():
    rows.append(dict(family='psi8_gate', model=f'{int(round(r["quantile"] * 100))}%', control='no',
                     note=f'tau {r.tau:.4f}, {int(r.n_use_ukan)} switched', n_test=int(r.n_test), mean_dice=r.mean_dice,
                     n_below_05=int(r.n_below_05), delta_vs_hsam_ctrl=r.delta_vs_hsam, p_vs_hsam_ctrl=r.p_vs_hsam))
E = pd.read_csv(os.path.join(args.disc, 'busi', 'results', 'ensemble', 'vote_hsam5_BUSI_summary.csv'), encoding='utf-8-sig').set_index('model')
r = E.loc['vote_hsam5']
rows.append(dict(family='ensemble', model='vote_hsam5', control='no', note='5 H-SAM models, majority vote', n_test=int(r.n_test),
                 mean_dice=r.mean_dice, n_below_05=int(r.n_below_05), delta_vs_hsam_ctrl=r.delta_vs_hsam_ctrl, p_vs_hsam_ctrl=r.p_vs_hsam_ctrl))
S = pd.DataFrame(rows)
OUT = os.path.join(args.disc, 'busi', 'results', 'analysis')
S.to_csv(os.path.join(OUT, 'models_overview_BUSI.csv'), index=False, encoding='utf-8-sig', float_format='%.4f')

COL = {'U-KAN': '#257de0', 'H-SAM': '#f47230', 'psi8_gate': '#00b894', 'ensemble': '#f2a600'}
NAME = {'U-KAN': 'U-KAN', 'H-SAM': 'H-SAM', 'psi8_gate': 'Ψ8 threshold → U-KAN, τ =', 'ensemble': 'H-SAM 5-model majority vote'}
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2})
y, ys, prev = [], 0.0, None
for fam in S.family:
    ys += 1.6 if (prev is not None and fam != prev) else 1.0
    y.append(ys)
    prev = fam
y = np.array(y)
fig, ax = plt.subplots(figsize=(8.2, 6.4))
for (_, r), yy in zip(S.iterrows(), y):
    ctl = r.control == 'yes'
    ax.barh(yy, r.mean_dice, height=0.72, color=COL[r.family], alpha=1.0 if ctl else 0.55, zorder=3)
    star = '*' if r.p_vs_hsam_ctrl == r.p_vs_hsam_ctrl and r.p_vs_hsam_ctrl < 0.05 else ''
    ax.text(1.12, yy, f'{r.mean_dice:.4f}{star}', ha='right', va='center', fontsize=8.5, color=INK,
            fontweight='bold' if ctl else 'normal', clip_on=False)
ax.set_yticks(y)
ax.set_yticklabels([(NAME[r.family] if r.family == 'ensemble' else f'{NAME[r.family]} {r.model}') + ('  (control)' if r.control == 'yes' else '') for _, r in S.iterrows()])
for t, (_, r) in zip(ax.get_yticklabels(), S.iterrows()):
    t.set_fontweight('bold' if r.control == 'yes' else 'normal')
c = ref.mean()
ax.axvline(c, color=INK2, lw=1, ls='--', zorder=4)
ax.text(c - 0.006, y.min() - 0.75, f'H-SAM control {c:.4f}', ha='right', va='center', fontsize=8, color=INK2)
ax.set_ylim(y.max() + 0.7, y.min() - 1.3)
ax.set_xlim(0, 1)
ax.set_xticks(np.arange(0, 1.01, 0.1))
ax.set_xlabel('mean Dice, BUSI test set (130 images, 256×256, last epoch)')
ax.grid(axis='x', color=GRID, lw=0.8, zorder=0)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.set_title('Highest: H-SAM 5-model majority vote 0.8326 (+0.0045, not significant)\n'
             'dark = control model; * = p < 0.05 vs H-SAM control (Wilcoxon)', fontsize=10, color=INK, loc='left')
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'models_overview_BUSI.png'), dpi=150, facecolor='white')
pd.set_option('display.width', 200)
print(S.round(4).to_string(index=False))
print(f'→ {OUT}/models_overview_BUSI.csv、models_overview_BUSI.png')
