"""
樹狀分流的圖（讀 tree_loss_<name>.csv、_leaf.csv、_percase.csv）
  tree_loss_<name>_flow.png  最終的樹：每個分支交給訓練集選出的專家
  tree_loss_<name>.png       分支 × 專家的平均 Dice
用法（psi-discussion 根目錄）：python busi/code/plot_tree_loss_hsam.py [結果資料夾] [name]
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'gating')
N = sys.argv[2] if len(sys.argv) > 2 else 'BUSI'
INK, INK2 = '#191919', '#666666'
M = pd.read_csv(os.path.join(R, f'tree_loss_{N}_leaf.csv'), encoding='utf-8-sig').set_index('leaf')
S = pd.read_csv(os.path.join(R, f'tree_loss_{N}.csv'), encoding='utf-8-sig').set_index('rule')
CH = S.loc['train']
E = [c for c in M.columns if c not in ('n', 'n_hard', 'n_train', 'control')]
Q = {'small': ('1. small', 'predicted area is small'), 'pieces': ('2. pieces', 'more than one piece (Ψ6)'),
     'contour': ('3. contour', 'irregular outline (Ψ1)'), 'rest': ('4. rest', 'only unstable under rotation')}
cmap = plt.get_cmap('RdBu')
fig, ax = plt.subplots(figsize=(13, 6.4))
ax.set_xlim(-4.1, len(E) + 1.3)
ax.set_ylim(5.6, -0.75)
ax.axis('off')
for x, s in ((-3.95, 'Branch (first match, top to bottom)'), (-0.62, 'images')):
    ax.text(x, -0.3, s, fontsize=10.5, fontweight='bold', color=INK, ha='left' if x < -1 else 'center', va='center')
for j, s in enumerate(['control'] + E):
    ax.text(j + 0.48, -0.3, s if j == 0 else f'Ψ8 + {s}', fontsize=10.5, fontweight='bold', color=INK, ha='center', va='center')
for i, k in enumerate(Q):
    r = M.loc[k]
    ax.text(-3.95, i + 0.33, Q[k][0], fontsize=12, fontweight='bold', color=INK, va='center')
    ax.text(-3.95, i + 0.63, Q[k][1], fontsize=10, color=INK2, va='center')
    ax.text(-0.62, i + 0.33, int(r.n), fontsize=12, color=INK, ha='center', va='center')
    ax.text(-0.62, i + 0.63, f'{int(r.n_hard)} hard', fontsize=9.5, color=INK2, ha='center', va='center')
    ax.add_patch(Rectangle((0.02, i + 0.03), 0.92, 0.9, color='#efefef'))
    ax.text(0.48, i + 0.48, f'{r.control:.3f}', fontsize=12, color=INK, ha='center', va='center')
    best = r[E].astype(float).idxmax()
    for j, e in enumerate(E, 1):
        d = r[e] - r.control
        ax.add_patch(Rectangle((j + 0.02, i + 0.03), 0.92, 0.9, color=cmap(0.5 + max(-0.4, min(0.4, d / 0.12 * 0.4)))))
        if e == CH[k]:
            ax.add_patch(Rectangle((j + 0.05, i + 0.06), 0.86, 0.84, fill=False, ec=INK, lw=2.4))
        elif e == best:
            ax.add_patch(Rectangle((j + 0.05, i + 0.06), 0.86, 0.84, fill=False, ec=INK, lw=1.3, ls=(0, (4, 3))))
        c = 'white' if abs(d) > 0.075 else INK
        ax.text(j + 0.48, i + 0.36, f'{r[e]:.3f}', fontsize=12, fontweight='bold' if e == best else 'normal', color=c, ha='center', va='center')
        ax.text(j + 0.48, i + 0.66, f'{d:+.3f}', fontsize=9.5, color=c, ha='center', va='center')
c = M.loc['control']
ax.text(-3.95, 4.33, 'not flagged', fontsize=12, fontweight='bold', color=INK, va='center')
ax.text(-3.95, 4.63, 'Ψ8 below threshold → control', fontsize=10, color=INK2, va='center')
ax.text(-0.62, 4.33, int(c.n), fontsize=12, color=INK, ha='center', va='center')
ax.text(-0.62, 4.63, f'{int(c.n_hard)} hard', fontsize=9.5, color=INK2, ha='center', va='center')
ax.add_patch(Rectangle((0.02, 4.03), 0.92, 0.9, color='#efefef'))
ax.text(0.48, 4.48, f'{c.control:.3f}', fontsize=12, color=INK, ha='center', va='center')
fig.text(0.02, 0.965, f'Which expert suits which kind of failure? ({N})', fontsize=14, fontweight='bold', color=INK, va='top')
fig.text(0.02, 0.915, 'Mean test Dice per branch; small number = change from the control; blue = better, red = worse.  '
         'Solid box = expert chosen on the training set (used), dashed = best on the test set.', fontsize=10, color=INK2, va='top')
fig.text(0.02, 0.03, f'Tree with the solid boxes: {CH.test_dice:.4f} (control {S.at["control", "test_dice"]:.4f}).  Branches are small (8–19 images), so check the choice on other data.', fontsize=9.5, color=INK2)
fig.subplots_adjust(0.01, 0.05, 0.99, 0.88)
fig.savefig(os.path.join(R, f'tree_loss_{N}.png'), dpi=150, facecolor='white')

# 流程圖
from matplotlib.patches import FancyBboxPatch  # noqa: E402

T = pd.read_csv(os.path.join(R, f'tree_loss_{N}_percase.csv'), encoding='utf-8-sig').set_index('case')
BLUE, GREY = '#1f6fb5', '#8a8a8a'
fig, ax = plt.subplots(figsize=(13, 9.2))
ax.set_xlim(0, 13)
ax.set_ylim(0, 9.2)
ax.axis('off')


def box(x, y, w, h, lines, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.12', fc=fc, ec=ec, lw=1.6))
    for i, (t, z, b) in enumerate(lines):
        ax.text(x + w / 2, y + h / 2 + ((len(lines) - 1) / 2 - i) * 0.27, t, ha='center', va='center', fontsize=z, fontweight='bold' if b else 'normal', color=INK)


def arrow(a, b, t, dx=0.0, dy=0.0):
    ax.annotate('', b, a, arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.6, shrinkA=0, shrinkB=0))
    ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, t, fontsize=10.5, fontweight='bold', color=INK2, ha='center', va='center')


def note(x, y, k, col):
    d = T[T.leaf == k]
    ax.text(x, y + 0.15, f'{len(d)} images, {int((d.hard == "yes").sum())} hard', fontsize=10.5, fontweight='bold', color=INK, va='center')
    ax.text(x, y - 0.15, f'Dice {d.control.mean():.3f}' + (f' → {d[col].mean():.3f}' if col != 'control' else ' (unchanged)'), fontsize=10.5, color=INK, va='center')


hd = T.hard == 'yes'
ax.text(0.2, 8.95, f'Symptom tree: control {T.control.mean():.4f} → {CH.test_dice:.4f}; {int(CH.hard_rescued)} of the {hd.sum()} hard images rescued', fontsize=14, fontweight='bold', color=INK, va='center')
ax.text(0.2, 8.6, f'{N}, {len(T)} test images.  Questions use only the control\'s predictions; thresholds and experts were chosen on the training set.', fontsize=10, color=INK2, va='center')
box(0.4, 7.45, 4.2, 0.75, [('Test image → control predicts', 11.5, True)], '#f3f3f3', GREY)
st = [('control', 'Unstable under rotation?', 'Ψ8 ≥ threshold', 6.1), ('small', 'Predicted area small?', 'smallest 30% of training', 4.75), ('pieces', 'More than one piece?', 'Ψ6 > 0', 3.4), ('contour', 'Irregular outline?', 'Ψ1 ≥ threshold', 2.05)]
prev = 7.45
for k, q, c, y in st:
    arrow((2.5, prev), (2.5, y + 0.85), {'control': '', 'small': 'yes'}.get(k, 'no'), 0.28)
    box(0.4, y, 4.2, 0.85, [(q, 12, True), (c, 10, False)], '#ffffff', INK)
    arrow((4.6, y + 0.42), (6.0, y + 0.42), 'no' if k == 'control' else 'yes', 0, 0.2)
    if k == 'control':
        box(6.0, y, 3.3, 0.85, [('keep the control', 12, True)], '#f3f3f3', GREY)
    else:
        box(6.0, y, 3.3, 0.85, [(f'Ψ8 + {CH[k]}', 12, True)], '#e3eefa', BLUE)
    note(9.6, y + 0.42, k, 'control' if k == 'control' else CH[k])
    prev = y
arrow((2.5, prev), (2.5, 1.55), 'no', 0.28)
box(0.4, 0.7, 4.2, 0.85, [(f'Ψ8 + {CH["rest"]}', 12, True)], '#e3eefa', BLUE)
note(4.9, 1.12, 'rest', CH['rest'])
ax.text(0.4, 0.25, 'Ψ8 + X = H-SAM trained with the Ψ8-flagged images weighted ×3, plus loss X.  Hard = control Dice < 0.5.', fontsize=10, color=INK2, va='center')
fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
fig.savefig(os.path.join(R, f'tree_loss_{N}_flow.png'), dpi=150, facecolor='white')
