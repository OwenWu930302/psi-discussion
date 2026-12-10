"""
異質化：所有 U-KAN × H-SAM 模型配對，各自用教授的兩模型路由（failure_diagnostics.py --two-model，routing_theory.pdf 第 D 部分）
  每一對：A = U-KAN 模型、B = H-SAM 模型，BUSI 測試集 130 張，last，遮罩縮到 256×256（最近鄰）
  設定事先固定、每一對都相同：子集 = dJ（兩個模型預測的 Jaccard 距離，不看標註）切在 0.05、0.15；
    預設模型 = 平均較好的那個（交叉驗證時在訓練折內決定）；α = 0.1、Hoeffding 門檻、5 折交叉驗證、每個子集至少 20 張
  每一對輸出：兩個模型的 Dice、平均差、換模型的上限（oracle gain）、平均 dJ、
    安全規則換了哪些子集、交叉驗證估計的增益（安全規則 / 直接規則）與 95% 信賴區間、分割驗證是否通過
  注意：配對很多，只看最好的那一對會偏樂觀；要看「全部配對中有幾對在交叉驗證後仍有增益」
  不包含測試集不是 130 張的模型（moved 系列）
輸出：--out（預設 psi-discussion/busi/results/gating/pairs_routing_BUSI.csv）
用法（hsam 環境，H-SAM 資料夾；failure_diagnostics.py 是教授的新版）：
  python pairs_routing.py
"""
import argparse
import importlib.util
import os

import cv2
import numpy as np
import pandas as pd

UKAN = ['base2', 'base3', 'psi1w3n', 'psi6w3n', 'psi8w3n', 'psi1w10n', 'psi6w10n', 'psi8w10n', 'psi1w20n', 'psi6w20n', 'psi8w20n',
        'shift', 'shift_r2', 'shift_drop1', 'shift_drop3', 'psi8w3n_shift', 'ssr', 'ssr_int', 'drop1', 'drop3', 'drop3_r2', 'speckle']
HSAM = ['ctrl', 'base', 'psi1w3n', 'psi6w3n', 'psi8w3n', 'ctrl_tc1', 'psi8w3n_tc1', 'ctrl_star5h', 'psi1w3n_star5h', 'ctrl_el1', 'psi8w3n_el1']
ap = argparse.ArgumentParser()
ap.add_argument('--fd', default='failure_diagnostics.py')
ap.add_argument('--ukan_out', default=os.path.expanduser('~/桌面/BUSI/U-KAN/Seg_UKAN/outputs'))
ap.add_argument('--hsam_out', default='../outputs')
ap.add_argument('--busi', default=os.path.expanduser('~/桌面/BUSI/U-KAN/Seg_UKAN/inputs/busi'))
ap.add_argument('--ukan', nargs='*', default=UKAN)
ap.add_argument('--hsam', nargs='*', default=HSAM)
ap.add_argument('--bins', nargs='*', default=['dJ=0.05,0.15'])
ap.add_argument('--out', default=os.path.expanduser('~/桌面/論文/psi-discussion/busi/results/gating/pairs_routing_BUSI.csv'))
args = ap.parse_args()
spec = importlib.util.spec_from_file_location('fd', args.fd)
fd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fd)
hasattr(fd, 'analyse_two_models') or exit(f'{args.fd} 沒有 analyse_two_models（要用教授的新版）')
N = 256
te = [l.strip() for l in open(os.path.join(args.hsam_out, '..', 'data', 'busi', 'lists', 'test_vol.txt')) if l.strip()]


def m256(f):
    a = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    return None if a is None else cv2.resize(a, (N, N), interpolation=cv2.INTER_NEAREST) > 127


def load(d):
    ms = [m256(os.path.join(d, c + '.png')) for c in te]
    return None if any(m is None for m in ms) else np.stack(ms)


gts = np.stack([m256(os.path.join(args.busi, 'masks', '0', c + '_mask.png')) for c in te])
MA, MB = {}, {}
for name, lst, root, sub, M in (('U-KAN', args.ukan, args.ukan_out, ('pred_last', 'val'), MA),
                                ('H-SAM', args.hsam, args.hsam_out, ('pred_last', 'test'), MB)):
    for m in lst:
        d = os.path.join(root, f'busi_{name.replace("-", "")}_{m}', *sub)
        x = load(d) if os.path.isdir(d) else None
        print(('✓ ' if x is not None else '－ 略過（找不到或不完整）') + f'{name} {m}：{d}')
        if x is not None:
            M[m] = x
print(f'\n測試集 {len(te)} 張；U-KAN {len(MA)} 個 × H-SAM {len(MB)} 個 = {len(MA) * len(MB)} 對\n')

rows = []
for a, pa in MA.items():
    for b, pb in MB.items():
        rws, s = fd.analyse_two_models(dict(gts=gts, preds_a=pa, preds_b=pb), bins=args.bins, default='auto', alpha=0.1,
                                       bound='hoeffding', cv=5, min_n=20, split_frac=0.5, seed=0)
        p, cf, sc = s['pooled'], s['cross_fitted'], s['split_certificate']
        rows.append(dict(ukan=a, hsam=b, dice_ukan=p['mean_dice_A'], dice_hsam=p['mean_dice_B'],
                         best_single=max(p['mean_dice_A'], p['mean_dice_B']),
                         mean_W=p['mean_W_lossA_minus_lossB'], wilcoxon_p=p['wilcoxon_p'], E_abs_W=p['E_abs_W'],
                         oracle_gain=p['oracle_gain_case_level'], mean_dJ=p['mean_dJ'],
                         default_in_sample=s['default_model_in_sample'],
                         n_switched_subsets=len(s['safe_assignment']['switched_subsets']),
                         switched_subsets='; '.join(s['safe_assignment']['switched_subsets']),
                         cf_gain_safe=cf['gain_safe_vs_best_single'], cf_gain_safe_lo=cf['gain_safe_ci95'][0], cf_gain_safe_hi=cf['gain_safe_ci95'][1],
                         cf_gain_plugin=cf['gain_plugin_vs_best_single'], cf_gain_plugin_lo=cf['gain_plugin_ci95'][0],
                         cf_gain_plugin_hi=cf['gain_plugin_ci95'][1],
                         split_certified=int(sc['certified']), split_G_hat=sc['G_hat'], split_lower_bound=sc['G_lower_bound']))
        print(f'{a:>14} × {b:<14} Dice {p["mean_dice_A"]:.4f} / {p["mean_dice_B"]:.4f}  上限 {p["oracle_gain_case_level"]:.4f}'
              f'  安全換 {len(s["safe_assignment"]["switched_subsets"])} 組  交叉驗證增益 {cf["gain_safe_vs_best_single"]:+.4f}'
              f'（直接規則 {cf["gain_plugin_vs_best_single"]:+.4f}）')
R = pd.DataFrame(rows)
os.makedirs(os.path.dirname(os.path.expanduser(args.out)), exist_ok=True)
R.to_csv(os.path.expanduser(args.out), index=False, encoding='utf-8-sig', float_format='%.4f')
print(f'\n共 {len(R)} 對')
print(f'  安全規則在全部資料上有換的配對：{int((R.n_switched_subsets > 0).sum())}')
print(f'  交叉驗證增益 > 0 的配對：安全規則 {int((R.cf_gain_safe > 1e-12).sum())}、直接規則 {int((R.cf_gain_plugin > 1e-12).sum())}')
print(f'  交叉驗證增益的 95% 信賴區間下界 > 0：安全規則 {int((R.cf_gain_safe_lo > 0).sum())}、直接規則 {int((R.cf_gain_plugin_lo > 0).sum())}')
print(f'  分割驗證通過：{int(R.split_certified.sum())}')
print(f'  上限（oracle gain）最大的 5 對：')
print(R.sort_values('oracle_gain', ascending=False).head(5)[['ukan', 'hsam', 'dice_ukan', 'dice_hsam', 'oracle_gain', 'cf_gain_safe', 'cf_gain_plugin']].round(4).to_string(index=False))
print(f'→ {args.out}')
