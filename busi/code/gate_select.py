"""
門檻選模型（gating）第 2 步：每張影像不看標註，決定用 H-SAM 還是 U-KAN 的預測
  規則（事先定好，不用測試集調整）：
    1. 先用 H-SAM（兩個模型中平均較好的那個）。
    2. 第一關：H-SAM 可疑？ = H-SAM 的 Ψ8 > τ_H，或 H-SAM 預測是空的
         不可疑 → 用 H-SAM（不需要 U-KAN）
    3. 第二關：U-KAN 穩定？ = U-KAN 的 Ψ8 ≤ τ_U，而且 U-KAN 預測不是空的
         穩定 → 改用 U-KAN；兩個都可疑 → 仍用 H-SAM
    τ = 該模型自己在訓練集 517 張的 Ψ8 第 q 分位數（預設 q = 0.7，即「最不穩定的 30%」，與加權清單相同）
        兩個模型的 Ψ8 大小差很多（U-KAN 大約是 H-SAM 的 5 倍），所以各自用自己的分布定門檻
  Ψ8 = 影像轉 15° 再預測、轉回後與原預測的 1 − Dice（不看標註）
  標註只在最後用來評估（Dice 在 256×256 計算，與 compare_UKAN_HSAM_BUSI.csv 相同）
輸入：--hsam = predict_hsam.py --psi 的輸出資料夾（percase_last.csv、pred_last/）
      --ukan = gate_psi_ukan.py 的輸出資料夾（percase.csv、pred/）
輸出（--out_dir，預設 psi-discussion/busi/results/gating）：
  gate_BUSI_thresholds.csv：兩個模型的門檻（推論時只需要這個檔）
  gate_BUSI_percase.csv：測試集每張的 Ψ8、是否可疑、選了哪個模型、三種 Dice
  gate_BUSI_summary.csv：只用 H-SAM / 只用 U-KAN / 門檻選模型 / 理想上限，與 q = 0.5–0.9 的敏感度（補充）
  gate_BUSI.png：左 = 每張影像兩個 Ψ8 與門檻；右 = 換成 U-KAN 的影像 Dice 變化
  --save_masks DIR：存選出來的預測遮罩（原始解析度）
用法（hsam 環境）：
  python gate_select.py --hsam ../outputs/gate/hsam_ctrl_last --ukan ../outputs/gate/ukan_base2_last --repo ~/桌面/論文/psi-discussion/busi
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
ap.add_argument('--ukan', required=True)
ap.add_argument('--busi', default=os.path.expanduser('~/桌面/BUSI/U-KAN/Seg_UKAN/inputs/busi'))
ap.add_argument('--repo', default=os.path.expanduser('~/桌面/論文/psi-discussion/busi'))
ap.add_argument('--out_dir', default=None, help='預設 <repo>/results/gating')
ap.add_argument('--q', type=float, default=0.7)
ap.add_argument('--hsam_name', default='hsam_ctrl')
ap.add_argument('--ukan_name', default='ukan_base2')
ap.add_argument('--save_masks', default=None)
args = ap.parse_args()
OUT = args.out_dir or os.path.join(os.path.expanduser(args.repo), 'results', 'gating')
os.makedirs(OUT, exist_ok=True)
N = 256
QS = (0.5, 0.6, 0.7, 0.8, 0.9)


def load(d, csvs, preds):
    d = os.path.expanduser(d)
    f = next((os.path.join(d, c) for c in csvs if os.path.exists(os.path.join(d, c))), None)
    f or exit(f'找不到 {d}/{csvs}')
    t = pd.read_csv(f, encoding='utf-8-sig')
    t['split'] = t.split.replace({'val': 'test'})
    t = t.set_index('case')
    pdir = next((os.path.join(d, p) for p in preds if os.path.isdir(os.path.join(d, p))), None)
    return t, pdir


H, HP = load(args.hsam, ['percase_last.csv', 'percase.csv'], ['pred_last', 'pred'])
K, KP = load(args.ukan, ['percase.csv', 'percase_last.csv', 'percase_best.csv'], ['pred', 'pred_last', 'pred_best'])
for nm, t in (('H-SAM', H), ('U-KAN', K)):
    'psi8_rotation' in t or exit(f'{nm} 沒有 psi8_rotation（H-SAM 要用 predict_hsam.py --psi）')
tr = sorted(H.index[H.split == 'train'])
te = sorted(H.index[H.split == 'test'])
assert tr == sorted(K.index[K.split == 'train']) and te == sorted(K.index[K.split == 'test']), '兩個模型的切分不同'
print(f'訓練集 {len(tr)} 張（定門檻）、測試集 {len(te)} 張（評估）')

# ---- 門檻：只用訓練集 ----
def taus(q):
    return float(H.loc[tr, 'psi8_rotation'].quantile(q)), float(K.loc[tr, 'psi8_rotation'].quantile(q))


tH, tK = taus(args.q)
thr = pd.DataFrame([
    dict(model=args.hsam_name, feature='psi8_rotation', quantile=args.q, tau=tH, train_n=len(tr),
         train_above=int((H.loc[tr, 'psi8_rotation'] > tH).sum()), train_empty=int((H.loc[tr, 'pred_pixels'] == 0).sum())),
    dict(model=args.ukan_name, feature='psi8_rotation', quantile=args.q, tau=tK, train_n=len(tr),
         train_above=int((K.loc[tr, 'psi8_rotation'] > tK).sum()), train_empty=int((K.loc[tr, 'pred_pixels'] == 0).sum()))])
thr.to_csv(os.path.join(OUT, 'gate_BUSI_thresholds.csv'), index=False, encoding='utf-8-sig', float_format='%.6g')
print(f'門檻（訓練集 Ψ8 第 {args.q:.0%} 分位）：H-SAM τ_H = {tH:.4f}、U-KAN τ_U = {tK:.4f}')


def decide(psiH, emptyH, psiK, emptyK, tH, tK):
    """推論時的規則：只用兩個模型自己的輸出，不用標註。回傳 (選的模型, 理由)"""
    if not (psiH > tH or emptyH):
        return 'hsam', 'hsam_stable'
    if psiK <= tK and not emptyK:
        return 'ukan', 'switch'
    return 'hsam', 'both_suspicious'


# ---- 評估用的 Dice（256×256；有遮罩就從遮罩算，沒有才用 CSV 的值） ----
def gt256(c):
    g = cv2.imread(os.path.join(os.path.expanduser(args.busi), 'masks', '0', c + '_mask.png'), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(g, (N, N), interpolation=cv2.INTER_NEAREST) > 127


def mask(pdir, c):
    m = cv2.imread(os.path.join(pdir, 'test', c + '.png'), cv2.IMREAD_GRAYSCALE)
    return None if m is None else m > 127


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


src = 'masks' if HP and KP and os.path.isdir(os.path.expanduser(args.busi)) else 'csv'
rows = []
for c in te:
    r = dict(case=c, hsam_psi8=H.at[c, 'psi8_rotation'], hsam_empty=int(H.at[c, 'pred_pixels'] == 0),
             ukan_psi8=K.at[c, 'psi8_rotation'], ukan_empty=int(K.at[c, 'pred_pixels'] == 0))
    if src == 'masks':
        g = gt256(c)
        for nm, pdir in (('hsam', HP), ('ukan', KP)):
            m = mask(pdir, c)
            m = cv2.resize(m.astype(np.uint8), (N, N), interpolation=cv2.INTER_NEAREST) > 0
            r[f'{nm}_dice'] = dice(m, g)
    else:
        r['hsam_dice'] = H.at[c, 'dice256'] if 'dice256' in H else H.at[c, 'dice']
        r['ukan_dice'] = K.at[c, 'dice256'] if 'dice256' in K else K.at[c, 'dice']
    rows.append(r)
T = pd.DataFrame(rows).set_index('case')
if src == 'csv':
    print('（找不到預測遮罩，Dice 取自 CSV）')


def run(tH, tK):
    ch = [decide(r.hsam_psi8, r.hsam_empty, r.ukan_psi8, r.ukan_empty, tH, tK) for r in T.itertuples()]
    model = np.array([m for m, _ in ch])
    return model, np.array([w for _, w in ch]), np.where(model == 'ukan', T.ukan_dice, T.hsam_dice)


model, why, gd = run(tH, tK)
T['hsam_suspicious'] = ((T.hsam_psi8 > tH) | (T.hsam_empty == 1)).astype(int)
T['ukan_suspicious'] = ((T.ukan_psi8 > tK) | (T.ukan_empty == 1)).astype(int)
T['choice'], T['reason'], T['gated_dice'] = model, why, gd
T['better_model'] = np.where(T.hsam_dice > T.ukan_dice + 1e-9, 'hsam', np.where(T.ukan_dice > T.hsam_dice + 1e-9, 'ukan', 'tie'))
T = T[['hsam_psi8', 'hsam_empty', 'hsam_suspicious', 'ukan_psi8', 'ukan_empty', 'ukan_suspicious', 'reason', 'choice',
       'hsam_dice', 'ukan_dice', 'gated_dice', 'better_model']]
T.to_csv(os.path.join(OUT, 'gate_BUSI_percase.csv'), encoding='utf-8-sig', float_format='%.4f')


def row(name, q, d, n_ukan, tH=np.nan, tK=np.nan):
    diff = d - T.hsam_dice.to_numpy()
    p = wilcoxon(d, T.hsam_dice).pvalue if np.any(np.abs(diff) > 1e-12) else np.nan
    return dict(strategy=name, quantile=q, tau_hsam=tH, tau_ukan=tK, n_test=len(d), n_use_ukan=int(n_ukan),
                mean_dice=float(np.mean(d)), median_dice=float(np.median(d)),
                n_below_05=int((d < 0.5).sum()), n_below_01=int((d < 0.1).sum()),
                delta_vs_hsam=float(np.mean(diff)), p_vs_hsam=p)


S = [row('always_hsam', np.nan, T.hsam_dice.to_numpy(), 0),
     row('always_ukan', np.nan, T.ukan_dice.to_numpy(), len(T)),
     row('gated', args.q, gd, (model == 'ukan').sum(), tH, tK),
     row('oracle', np.nan, np.maximum(T.hsam_dice, T.ukan_dice).to_numpy(), (T.ukan_dice > T.hsam_dice).sum())]
for q in QS:                                                      # 補充：門檻分位數的敏感度（主結果只看 q = args.q）
    a, b = taus(q)
    m, _, d = run(a, b)
    S.append(row('sensitivity', q, d, (m == 'ukan').sum(), a, b))
S = pd.DataFrame(S)
S.to_csv(os.path.join(OUT, 'gate_BUSI_summary.csv'), index=False, encoding='utf-8-sig', float_format='%.4f')

# ---- 圖 ----
C_U, C_H, GREY = '#257de0', '#f47230', '#9a9a9a'
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={'width_ratios': [1.1, 1]})
lo = 5e-3
x, y = T.hsam_psi8.clip(lower=lo), T.ukan_psi8.clip(lower=lo)
a1.axvspan(tH, 1.2, ymin=0, ymax=(np.log10(tK) - np.log10(lo)) / (np.log10(1.2) - np.log10(lo)), color=C_U, alpha=0.08, lw=0)
a1.axvline(tH, color=INK2, lw=1, ls='--')
a1.axhline(tK, color=INK2, lw=1, ls='--')
for b, col, lab in (('hsam', C_H, 'H-SAM better (by GT)'), ('ukan', C_U, 'U-KAN better (by GT)'), ('tie', GREY, 'same')):
    s = T.better_model == b
    a1.scatter(x[s], y[s], s=20, color=col, edgecolor='white', linewidth=0.8, label=f'{lab}: {int(s.sum())}', zorder=3)
a1.set_xscale('log')
a1.set_yscale('log')
a1.set_xlim(lo, 1.2)
a1.set_ylim(lo, 1.2)
a1.set_xlabel(f'H-SAM Ψ8 (τ_H = {tH:.3f})')
a1.set_ylabel(f'U-KAN Ψ8 (τ_U = {tK:.3f})')
a1.text(1.1, lo * 1.3, 'switch to U-KAN', ha='right', va='bottom', color=C_U, fontsize=8.5)
a1.set_title(f'Test images (130): switched {int((model == "ukan").sum())} to U-KAN', fontsize=10, color=INK, loc='left')
a1.legend(frameon=False, loc='upper left', fontsize=8)
sw = T[T.choice == 'ukan'].sort_values('hsam_dice')
yy = np.arange(len(sw))
for i, r in enumerate(sw.itertuples()):
    a2.plot([r.hsam_dice, r.ukan_dice], [i, i], color=GRID if abs(r.ukan_dice - r.hsam_dice) < 1e-9 else INK2, lw=1, zorder=1)
a2.scatter(sw.hsam_dice, yy, s=24, color=C_H, label='H-SAM', zorder=3)
a2.scatter(sw.ukan_dice, yy, s=24, color=C_U, label='U-KAN (used)', zorder=3)
a2.set_yticks(yy)
a2.set_yticklabels(sw.index, fontsize=7)
a2.set_xlim(-0.02, 1.02)
a2.set_xlabel('Dice (256×256)')
a2.axvline(0.5, color=GRID, lw=0.8, zorder=0)
up, dn = int((sw.ukan_dice > sw.hsam_dice).sum()), int((sw.ukan_dice < sw.hsam_dice).sum())
g = S[S.strategy == 'gated'].iloc[0]
h = S[S.strategy == 'always_hsam'].iloc[0]
a2.set_title(f'Switched images: better {up}, worse {dn}   mean {h.mean_dice:.4f} → {g.mean_dice:.4f}', fontsize=10, color=INK, loc='left')
a2.legend(frameon=False, loc='upper left', fontsize=8)
for ax in (a1, a2):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'gate_BUSI.png'), dpi=150, facecolor='white')

if args.save_masks:                                               # 選出來的遮罩，存成原始解析度
    od = os.path.expanduser(args.save_masks)
    os.makedirs(od, exist_ok=True)
    for c, m in zip(T.index, model):
        img = cv2.imread(os.path.join(os.path.expanduser(args.busi), 'images', c + '.png'), cv2.IMREAD_GRAYSCALE)
        p = cv2.imread(os.path.join(HP if m == 'hsam' else KP, 'test', c + '.png'), cv2.IMREAD_GRAYSCALE)
        p = cv2.resize(p, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(od, c + '.png'), (p > 127).astype(np.uint8) * 255)
    print(f'→ {od}（{len(T)} 張）')

pd.set_option('display.width', 200)
print(S.round(4).to_string(index=False))
print(T.reason.value_counts().to_string())
print(f'→ {OUT}/gate_BUSI_thresholds.csv、gate_BUSI_percase.csv、gate_BUSI_summary.csv、gate_BUSI.png')
