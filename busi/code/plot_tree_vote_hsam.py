"""
第 13 節的圖：多個 H-SAM 合用（門檻、樹狀、投票、選專家）與單一模型的比較
  讀 results/gating/tree_vote_BUSI_percase.csv（tree_vote_hsam.py）、stable_expert_BUSI_percase.csv（stable_expert_hsam.py）→ tree_vote_BUSI.png
用法（psi-discussion 根目錄）：python busi/code/plot_tree_vote_hsam.py
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'gating')
INK, INK2, GRID, GREY, BLUE = '#191919', '#666666', '#e4e4e4', '#9a9a9a', '#1f6fb5'
T = pd.read_csv(os.path.join(R, 'tree_vote_BUSI_percase.csv'), encoding='utf-8-sig').set_index('case')
E = pd.read_csv(os.path.join(R, 'stable_expert_BUSI_percase.csv'), encoding='utf-8-sig').set_index('case').loc[T.index]
hard = T.hard == 'yes'
pick = lambda col: pd.Series([E.at[c, E.at[c, col]] for c in T.index], T.index)
G = [('single model', [('control', T.ctrl), ('Ψ8 weight', T.psi8w3n), ('Ψ8 weight + rotation', T.psi8w3n_tc1), ('Ψ8 weight + JEPA', E.J)]),
     ('threshold: low Ψ → control, high Ψ → expert', [
         ('Ψ8 weight, only when Ψ8 is high', T.ctrl.where(T.route != 'psi8', T.psi8w3n)),
         ('Ψ8 weight + rotation, only when Ψ8 is high', T.ctrl.where(T.route != 'psi8', T.psi8w3n_tc1)),
         ('tree Ψ8 → Ψ1 → Ψ6 (weight + rotation)', T.tree_tc1)]),
     ('choose one of three experts per image', [('by highest score', pick('score_choice')), ('by most stable prediction', pick('stable_choice'))]),
     ('majority vote', [('Ψ1, Ψ6, Ψ8 (weight + rotation)', T.vote_tc1), ('rotation, elastic, JEPA (all Ψ8 weight)', E.vote3), ('ten Ψ8-weighted models', T.vote_psi8)])]
rows = [(g, n, d) for g, L in G for n, d in L]
best = max(d.mean() for _, _, d in rows)
fig, ax = plt.subplots(1, 2, figsize=(14, 7.6), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.05))
y, ys, last = 0, [], None
for g, n, d in rows:
    if g != last:
        y += 0.75
        ax[0].text(0.794, y, g, fontsize=9.5, fontweight='bold', color=INK, va='center', ha='left')
        y += 0.8
        last = g
    ys.append(y)
    col = GREY if g == 'single model' else BLUE
    for a, v, ref, f in ((ax[0], d.mean(), T.ctrl.mean(), '{:.4f}'), (ax[1], d[hard].mean(), T.ctrl[hard].mean(), '{:.3f}')):
        a.plot([ref, v], [y, y], color=col, lw=2, zorder=2)
        a.scatter([v], [y], s=70, color=col, zorder=3)
        a.annotate(f.format(v), (v, y), xytext=(9 if v >= ref else -9, 0), textcoords='offset points', va='center',
                   ha='left' if v >= ref else 'right', fontsize=9.5, color=INK, fontweight='bold' if a is ax[0] and v == best else 'normal')
    ax[0].text(0.8172, y, n, ha='right', va='center', fontsize=9.3, color=INK)
    same = (d - T.ctrl).abs().max() < 1e-12
    ax[0].text(0.8547, y, '' if same else f'p = {wilcoxon(d, T.ctrl).pvalue:.2f}', ha='right', va='center', fontsize=9, color=INK2)
    ax[1].text(0.375, y, f'{int((d[hard] >= 0.5).sum())} / {hard.sum()}', ha='center', va='center', fontsize=10, color=INK)
    y += 0.85
for a, t, ref in ((ax[0], f'Test Dice ({len(T)} images)', T.ctrl.mean()), (ax[1], f'Mean Dice of the {hard.sum()} hardest images', T.ctrl[hard].mean())):
    a.set_ylim(y, -0.1)
    a.axvline(ref, color=INK2, lw=1.1, ls='--', zorder=1)
    a.set_yticks([])
    a.tick_params(length=0, labelsize=9, colors=INK2)
    a.set_axisbelow(True)
    for s in a.spines.values():
        s.set_visible(False)
ax[0].set_xlim(0.794, 0.855)
ax[0].set_xticks([0.825, 0.83, 0.835, 0.84, 0.845])
ax[1].set_xlim(0.19, 0.39)
ax[1].set_xticks([0.2, 0.25, 0.3, 0.35])
for a in ax:
    a.grid(axis='x', color=GRID, lw=0.8)
ax[0].text(0.8222, -0.1, f'Test Dice ({len(T)} images)', fontsize=10.5, fontweight='bold', color=INK, va='bottom')
ax[0].text(0.8547, -0.1, 'vs control', fontsize=8.8, color=INK2, va='bottom', ha='right')
ax[1].text(0.19, -0.1, f'Mean Dice of the {hard.sum()} hardest images', fontsize=10.5, fontweight='bold', color=INK, va='bottom')
ax[1].text(0.375, -0.1, 'rescued (≥ 0.5)', fontsize=8.8, color=INK2, va='bottom', ha='center')
fig.text(0.02, 0.975, f'Using several H-SAM models together: voting is highest ({best:.4f}), a Ψ8 threshold reaches 0.8397', fontsize=13, fontweight='bold', color=INK, va='top')
fig.text(0.02, 0.937, 'BUSI, last epoch.  Dashed = control.  Hardest = control Dice < 0.5.  p = Wilcoxon vs control, not corrected for the number of rules tried.', fontsize=9.5, color=INK2, va='top')
fig.subplots_adjust(left=0.02, right=0.99, top=0.86, bottom=0.05)
fig.savefig(os.path.join(R, 'tree_vote_BUSI.png'), dpi=150, facecolor='white')
for g, n, d in rows:
    print(f'{n:45s}{d.mean():.4f} {d[hard].mean():.3f} {int((d[hard] >= .5).sum())} p={wilcoxon(d, T.ctrl).pvalue if (d - T.ctrl).abs().max() > 0 else 1:.3f}')
