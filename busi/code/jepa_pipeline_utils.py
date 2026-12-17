"""
jepa_pipeline_utils.py -- numpy/scipy helpers for jepa_expert_pipeline.py (no PyTorch needed).

Everything that does not need a neural network lives here so that it can be tested on its own:

    python jepa_pipeline_utils.py --selftest

Contents
  * metrics / folds:      dice_np, dice_batch, kfold_indices, auroc
  * synthesis (step 4):   remove_lesion, synthesize_case, select_synthetic
  * routing (step 6):     quantile_grid, choose_tau, certify_gain, route_and_certify,
                          psi_surprise, pairwise_disagreement
  * JEPA (step 1):        sample_block_masks   (I-JEPA style context/target blocks on a token grid)
  * testing:              make_smoke_data

Images are float arrays in [0,1] with shape (H,W); masks are {0,1} arrays with the same shape.
"""
# [註解] 整體：jepa_expert_pipeline.py 用到的 numpy 小工具（不需要 PyTorch，可單獨測試：python jepa_pipeline_utils.py --selftest）
# [註解] 本檔未修改程式，只加了 # [註解]
import argparse
import sys

import numpy as np
from scipy import ndimage
from scipy.stats import rankdata


# ----------------------------------------------------------------------------
# metrics and folds
# ----------------------------------------------------------------------------
# [註解] Dice = 2|A∩B| / (|A|+|B|)，兩個二值遮罩的重疊程度（0–1）
def dice_np(p, g, eps=1e-8):
    p = np.asarray(p, bool)
    g = np.asarray(g, bool)
    return float((2.0 * (p & g).sum() + eps) / (p.sum() + g.sum() + eps))


# [註解] 一批影像各自的 Dice
def dice_batch(P, G):
    return np.array([dice_np(p, g) for p, g in zip(P, G)])


# [註解] 把 n 張打亂後分成 k 份，回傳 k 組（訓練, 驗證）編號（第 3 步的 5 折交叉）
def kfold_indices(n, k, seed=0):
    """List of k (train_idx, val_idx) pairs; the val parts partition range(n)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    out = []
    for i in range(k):
        val = np.sort(folds[i])
        tr = np.sort(np.concatenate([folds[j] for j in range(k) if j != i]))
        out.append((tr, val))
    return out


# [註解] 旗標分數抓失敗影像的 AUROC（0.5 = 亂猜，1 = 完全分開）
def auroc(score, label):
    score = np.asarray(score, float)
    label = np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ----------------------------------------------------------------------------
# synthesis of failure-mimicking cases (step 4)
# ----------------------------------------------------------------------------
# [註解] 遮罩的外框（上下左右），可加邊界
def bbox(mask, margin=0):
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return None
    h, w = mask.shape
    return (max(ys.min() - margin, 0), min(ys.max() + 1 + margin, h),
            max(xs.min() - margin, 0), min(xs.max() + 1 + margin, w))


# [註解] 把背景影像原本的腫瘤抹掉：用腫瘤周圍一圈的平均與標準差產生斑點狀雜訊填進去，邊緣羽化（不是學出來的修補）
def remove_lesion(img, mask, ring=6, grow=3, feather=2.0, rng=None):
    """Fill the lesion region with texture statistically matched to the surrounding ring.

    The fill is N(ring mean, ring std), lightly smoothed to keep speckle-like grain, and blended with a
    feathered alpha.  It is a plain background reconstruction, not a learned inpainting model.
    """
    rng = np.random.default_rng() if rng is None else rng
    m = ndimage.binary_dilation(mask > 0, iterations=grow)
    outer = ndimage.binary_dilation(m, iterations=ring)
    rim = outer & ~m
    if rim.sum() < 10:
        rim = ~m
    mu, sd = float(img[rim].mean()), float(img[rim].std())
    fill = rng.normal(mu, max(sd, 1e-3), size=img.shape)
    fill = ndimage.gaussian_filter(fill, 0.8)
    fill = fill * (sd / max(fill[rim].std(), 1e-6)) + (mu - fill[rim].mean() * (sd / max(fill[rim].std(), 1e-6)))
    alpha = ndimage.gaussian_filter(m.astype(float), feather)
    alpha = np.clip(alpha, 0, 1)
    return np.clip(img * (1 - alpha) + fill * alpha, 0, 1)


# [註解] 遮罩外面一圈像素的平均亮度（當作局部背景亮度）
def _ring_mean(img, mask, ring=8, grow=2):
    m = ndimage.binary_dilation(mask > 0, iterations=grow)
    rim = ndimage.binary_dilation(m, iterations=ring) & ~m
    return float(img[rim].mean()) if rim.sum() > 0 else float(img.mean())


# [註解] 合成一張影像：背景影像先抹掉自己的腫瘤 → 把另一張的腫瘤切下來，縮放 0.7–1.3、旋轉 ±20°
# [註解] → 腫瘤和背景的對比乘上 c（0.4–1.0，c 小 = 低對比，模仿容易失敗的影像）、gamma、斑點雜訊 → 羽化貼上
# [註解] center 有給就貼在原本失敗影像的腫瘤附近；回傳（影像, 標註, 參數）
def synthesize_case(bg_img, bg_mask, les_img, les_mask, rng, center=None, scale=(0.7, 1.3), rot_deg=20.0,
                    contrast=(0.4, 1.0), gamma=(0.8, 1.25), speckle=0.08, margin=6, max_tries=20,
                    forbid=None):
    """Paste the lesion of (les_img, les_mask) into the background of (bg_img, bg_mask).

    The background has its own lesion (if any, bg_mask>0) removed first.  The pasted lesion is scaled, rotated,
    its contrast against the local background is multiplied by c ~ U(contrast) (c<1 mimics a low-contrast
    failure), a gamma jitter and multiplicative speckle are applied, and it is blended with a feathered edge.

    center : (y,x) target centre, or None for a random location.  forbid : optional boolean map of pixels the
    lesion must not overlap (for example the anchor's wrong prediction, or the original lesion).
    Returns (image, mask, info) or None if no placement fits.
    """
    H, W = bg_img.shape
    base = remove_lesion(bg_img, bg_mask, rng=rng) if (bg_mask is not None and bg_mask.sum() > 0) else bg_img.copy()
    bb = bbox(les_mask, margin)
    if bb is None:
        return None
    y0, y1, x0, x1 = bb
    patch, pm = les_img[y0:y1, x0:x1], (les_mask[y0:y1, x0:x1] > 0).astype(float)
    for _ in range(max_tries):
        s = rng.uniform(*scale)
        ang = rng.uniform(-rot_deg, rot_deg)
        p2 = ndimage.rotate(ndimage.zoom(patch, s, order=1), ang, reshape=True, order=1, mode="nearest")
        m2 = ndimage.rotate(ndimage.zoom(pm, s, order=1), ang, reshape=True, order=1, mode="constant", cval=0.0) > 0.5
        if m2.sum() < 30:
            continue
        ph, pw = m2.shape
        if ph >= H - 2 or pw >= W - 2:
            continue
        if center is None:
            cy, cx = rng.integers(ph // 2 + 1, H - ph // 2 - 1), rng.integers(pw // 2 + 1, W - pw // 2 - 1)
        else:
            cy = int(np.clip(center[0] + rng.normal(0, H * 0.03), ph // 2 + 1, H - ph // 2 - 1))
            cx = int(np.clip(center[1] + rng.normal(0, W * 0.03), pw // 2 + 1, W - pw // 2 - 1))
        ty, tx = cy - ph // 2, cx - pw // 2
        full_m = np.zeros((H, W), bool)
        full_m[ty:ty + ph, tx:tx + pw] = m2
        if forbid is not None and (full_m & forbid).any():
            continue
        # local background level at the target and the patch's own surrounding level
        bg_level = _ring_mean(base, full_m)
        c = rng.uniform(*contrast)
        g = rng.uniform(*gamma)
        les = np.clip(p2, 0, 1) ** g
        # lesion-vs-surround contrast of the source is multiplied by c and re-anchored at the target background
        ring_src = _ring_mean(les, m2)
        patch_c = bg_level + c * (les - ring_src)
        patch_c = patch_c * (1 + speckle * ndimage.gaussian_filter(rng.normal(size=patch_c.shape), 0.7))
        out_full = np.zeros((H, W))
        out_full[ty:ty + ph, tx:tx + pw] = patch_c
        alpha = np.clip(ndimage.gaussian_filter(full_m.astype(float), 1.5), 0, 1)
        out = np.clip(base * (1 - alpha) + out_full * alpha, 0, 1)
        info = dict(scale=s, rot=ang, contrast=c, gamma=g, center=(cy, cx), area=int(full_m.sum()),
                    bg_level=bg_level)
        return out.astype(np.float32), full_m.astype(np.uint8), info
    return None


# [註解] 挑合成影像，三個條件都要成立：(1) anchor 在它上面失敗（Dice < 0.5）
# [註解] (2) 特徵向量離最近的真正失敗影像夠近（距離 ≤ 條件 1 通過者的中位數）(3) 梯度和 D1 失敗影像方向一致（cos > 0）
def select_synthetic(E_syn, dice_syn_anchor, E_fail, delta=0.5, emb_quantile=0.5, max_emb_dist=None,
                     grad_score=None):
    """Keep a synthetic candidate iff (i) the anchor fails on it (Dice < delta), (ii) its embedding is close to a
    real failure, and (iii) if grad_score is given, <g_val_fail, g_j> > 0.

    Closeness: nearest-real-failure Euclidean distance <= max_emb_dist if given, otherwise <= the emb_quantile
    quantile of that distance among candidates that already satisfy (i).  This makes the accepted law the
    law of rejection sampling used in Prop. E4 (the acceptance rule may depend on the anchor, never on the expert).
    Returns (keep_bool, dist_to_nearest_failure, threshold).
    """
    E_syn = np.asarray(E_syn, float)
    E_fail = np.asarray(E_fail, float)
    d = np.sqrt(((E_syn[:, None, :] - E_fail[None, :, :]) ** 2).sum(-1)).min(1)
    fails = np.asarray(dice_syn_anchor) < delta
    if max_emb_dist is None:
        thr = float(np.quantile(d[fails], emb_quantile)) if fails.any() else float("nan")
    else:
        thr = float(max_emb_dist)
    keep = fails & (d <= thr)
    if grad_score is not None:
        keep &= np.asarray(grad_score) > 0
    return keep, d, thr


# ----------------------------------------------------------------------------
# routing (step 6): flag, threshold, certificate
# ----------------------------------------------------------------------------
# [註解] 門檻候選：D1 旗標分數的第 50 到 99 百分位，共 20 個
def quantile_grid(scores, K=20):
    """A grid of K thresholds fixed from the selection split only (quantiles 0.5 ... 0.99)."""
    return np.quantile(np.asarray(scores, float), np.linspace(0.5, 0.99, K))


# [註解] 選門檻 τ：讓「交給專家的增益」平均 = mean(1[分數 ≥ τ] × (anchor 的 loss − 專家的 loss)) 最大
def choose_tau(score, L0, Lt, grid):
    """Maximize the empirical routed gain  mean( 1[score>=tau] * (L0 - Lt) )  over the grid."""
    score, L0, Lt = map(np.asarray, (score, L0, Lt))
    gains = np.array([(((score >= t) * (L0 - Lt)).mean()) for t in grid])
    i = int(np.argmax(gains))
    return float(grid[i]), float(gains[i])


# [註解] 認證：在 D2（沒參與選擇）上算增益的 Hoeffding 下界 = 平均增益 − sqrt(2 ln(1/δ) / n)，δ = 0.1
# [註解] 下界 > 0 → 有 90% 信心分流真的有幫助（certified）
def certify_gain(score, L0, Lt, tau, delta=0.1):
    """Hoeffding lower bound on the population routed gain G(tau) from a held-out split.

    Per-case value 1[score>=tau](L0-Lt) lies in [-1,1] (range 2), so with probability >= 1-delta
    G(tau) >= G_hat - sqrt(2 ln(1/delta)/n).   tau must have been chosen WITHOUT this split.
    """
    v = (np.asarray(score) >= tau) * (np.asarray(L0) - np.asarray(Lt))
    n = len(v)
    g = float(v.mean())
    margin = float(np.sqrt(2 * np.log(1 / delta) / n))
    return dict(gain_hat=g, margin=margin, lower_bound=g - margin, n=n, delta=delta,
                certified=bool(g - margin > 0))


# [註解] 在 D1 選門檻 τ，在 D2 認證一次（第 6 步的主函式）
def route_and_certify(sel, cert, K=20, delta=0.1):
    """sel, cert: dicts with 'score','L0','Lt' (arrays).  Choose tau on sel, certify once on cert."""
    grid = quantile_grid(sel["score"], K)
    tau, g_sel = choose_tau(sel["score"], sel["L0"], sel["Lt"], grid)
    c = certify_gain(cert["score"], cert["L0"], cert["Lt"], tau, delta)
    c.update(tau=tau, gain_on_selection=g_sel, flagged_fraction_cert=float((np.asarray(cert["score"]) >= tau).mean()))
    return c


# [註解] 驚訝度風險 = 預測區域外的驚訝度 / (內 + 外)：預測出來的「腫瘤」反而不比周圍驚訝 → 可能選錯地方；沒有預測 → 1
# [註解] （教授註明：這是要驗證的假設，看 AUROC）
def psi_surprise(surprise_map, pred_mask):
    """Label-free failure risk from a JEPA latent-surprise map and the anchor's predicted mask.

    risk = s_out / (s_in + s_out), s_in / s_out = mean surprise inside / outside the predicted region.
    A predicted region that is LESS surprising than its surroundings (risk -> 1) looks like ordinary tissue,
    so the anchor probably picked the wrong place.  An empty prediction gets risk 1.0.
    This is a hypothesis to be validated (AUROC within the set of valid-looking masks, Prop. C4c); it is not
    guaranteed by any theorem.
    """
    m = np.asarray(pred_mask) > 0
    if m.sum() == 0:
        return 1.0
    if m.all():
        return 0.5
    s_in = float(surprise_map[m].mean())
    s_out = float(surprise_map[~m].mean())
    return s_out / (s_in + s_out + 1e-12)


# [註解] 多個預測遮罩兩兩 (1 − Dice) 的平均（TTA 不一致度）
def pairwise_disagreement(masks):
    """Mean (1 - Dice) between all pairs of predicted masks (for example TTA views already mapped back)."""
    n = len(masks)
    if n < 2:
        return 0.0
    v = [1.0 - dice_np(masks[i], masks[j]) for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(v))


# ----------------------------------------------------------------------------
# JEPA block masks (step 1)
# ----------------------------------------------------------------------------
# [註解] I-JEPA 的遮罩：在 16×16 格上隨機畫 4 個目標矩形（各佔 15–20% 面積、長寬比 0.75–1.5），
# [註解] 看得到的區域 = 一個大矩形（85–100%）扣掉所有目標格；回傳（看得到的格子編號, [4 個目標的格子編號]）
# [註解] H-SAM 的 JEPA loss 直接用這個函式
def sample_block_masks(grid, rng, n_target=4, tgt_scale=(0.15, 0.2), tgt_ar=(0.75, 1.5), ctx_scale=(0.85, 1.0)):
    """I-JEPA style masks on a grid x grid token map.

    Returns (context_idx, [target_idx_1, ...]) of flattened token indices.  Target blocks are random rectangles;
    the context is a large rectangle from which every target token is removed, so context and targets are disjoint.
    """
    def rect(scale, ar):
        area = rng.uniform(*scale) * grid * grid
        a = rng.uniform(*ar)
        h = int(np.clip(round(np.sqrt(area / a)), 1, grid))
        w = int(np.clip(round(np.sqrt(area * a)), 1, grid))
        y = rng.integers(0, grid - h + 1)
        x = rng.integers(0, grid - w + 1)
        m = np.zeros((grid, grid), bool)
        m[y:y + h, x:x + w] = True
        return m
    tgts = [rect(tgt_scale, tgt_ar) for _ in range(n_target)]
    allt = np.zeros((grid, grid), bool)
    for t in tgts:
        allt |= t
    ctx = rect(ctx_scale, (1.0, 1.0)) & ~allt
    if ctx.sum() == 0:
        ctx = ~allt
    return np.flatnonzero(ctx.ravel()), [np.flatnonzero(t.ravel()) for t in tgts]


# ----------------------------------------------------------------------------
# synthetic smoke data (ultrasound-like blobs) for testing the pipeline
# ----------------------------------------------------------------------------
# [註解] 測試用假資料：斑點背景 + 一個橢圓低回音病灶，部分是低對比的小病灶（困難影像）
def make_smoke_data(n=60, hw=96, seed=0, low_contrast_frac=0.3):
    """Speckled background with one elliptical hypoechoic lesion per image.  A fraction are low-contrast and
    small (the 'hard' cases).  Returns images (n,hw,hw) float32, masks (n,hw,hw) uint8, hard flags (n,)."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, hw, hw), np.float32)
    Y = np.zeros((n, hw, hw), np.uint8)
    hard = np.zeros(n, bool)
    yy, xx = np.mgrid[:hw, :hw]
    for i in range(n):
        h = rng.random() < low_contrast_frac
        hard[i] = h
        bg = 0.5 + 0.1 * rng.normal()
        img = bg + ndimage.gaussian_filter(rng.normal(size=(hw, hw)), 1.2) * 0.35
        # a distractor shadow band in some images
        if rng.random() < 0.5:
            cx0 = rng.integers(10, hw - 10)
            img *= 1 - 0.25 * np.exp(-((xx - cx0) / 8.0) ** 2)
        r = rng.uniform(5, 9) if h else rng.uniform(10, 18)
        a, b = r * rng.uniform(0.8, 1.2), r * rng.uniform(0.8, 1.2)
        cy, cx = rng.integers(int(r) + 3, hw - int(r) - 3, size=2)
        th = rng.uniform(0, np.pi)
        u = (xx - cx) * np.cos(th) + (yy - cy) * np.sin(th)
        v = -(xx - cx) * np.sin(th) + (yy - cy) * np.cos(th)
        m = (u / a) ** 2 + (v / b) ** 2 <= 1
        depth = rng.uniform(0.08, 0.15) if h else rng.uniform(0.25, 0.4)
        soft = ndimage.gaussian_filter(m.astype(float), 1.5)
        img = img - depth * soft
        img = img * (1 + 0.1 * rng.normal(size=img.shape))
        X[i] = np.clip(img, 0, 1)
        Y[i] = m.astype(np.uint8)
    return X, Y, hard


# ----------------------------------------------------------------------------
# self-test
# ----------------------------------------------------------------------------
# [註解] 自我測試：檢查上面每個函式的結果
def selftest():
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")

    rng = np.random.default_rng(0)
    # folds
    folds = kfold_indices(53, 5, seed=1)
    allv = np.sort(np.concatenate([v for _, v in folds]))
    check("k-fold validation parts partition the data", np.array_equal(allv, np.arange(53)) and
          all(len(set(t) & set(v)) == 0 for t, v in folds))
    # auroc
    s = np.r_[rng.normal(1, 1, 200), rng.normal(0, 1, 200)]
    l = np.r_[np.ones(200, bool), np.zeros(200, bool)]
    a = auroc(s, l)
    check("AUROC of N(1,1) vs N(0,1) ~ 0.76", abs(a - 0.760) < 0.04, f"({a:.3f})")
    check("AUROC of a constant score is 0.5", abs(auroc(np.zeros(400), l) - 0.5) < 1e-12)
    # smoke data + synthesis
    X, Y, hard = make_smoke_data(30, 96, seed=2)
    check("smoke data has lesions and a hard subset", Y.sum() > 0 and hard.any() and (~hard).any())
    i = int(np.where(~hard)[0][0])
    j = int(np.where(~hard)[0][1])
    img, msk = X[i], Y[i]
    bgi = remove_lesion(img, msk, rng=np.random.default_rng(5))
    ring = ndimage.binary_dilation(msk > 0, iterations=10) & ~ndimage.binary_dilation(msk > 0, iterations=5)
    inside = ndimage.binary_erosion(msk > 0, iterations=3)
    err_before = abs(img[inside].mean() - img[ring].mean())
    err_after = abs(bgi[inside].mean() - img[ring].mean())
    check("lesion removal makes the old lesion region match its surroundings", err_after < 0.35 * err_before,
          f"(|in-ring| {err_before:.3f} -> {err_after:.3f})")
    res = synthesize_case(X[i], Y[i], X[j], Y[j], np.random.default_rng(3), contrast=(0.4, 0.4), scale=(1.0, 1.0),
                          rot_deg=0.0, gamma=(1.0, 1.0), speckle=0.0)
    check("synthesis returns a case", res is not None)
    if res is not None:
        im2, m2, info = res
        ring2 = ndimage.binary_dilation(m2 > 0, iterations=10) & ~ndimage.binary_dilation(m2 > 0, iterations=5)
        in2 = ndimage.binary_erosion(m2 > 0, iterations=3)
        ring_s = ndimage.binary_dilation(Y[j] > 0, iterations=10) & ~ndimage.binary_dilation(Y[j] > 0, iterations=5)
        in_s = ndimage.binary_erosion(Y[j] > 0, iterations=3)
        c_src = X[j][ring_s].mean() - X[j][in_s].mean()
        c_new = im2[ring2].mean() - im2[in2].mean()
        check("pasted lesion contrast is ~0.4x the source contrast", 0.2 < c_new / c_src < 0.65,
              f"(ratio {c_new / c_src:.2f}, source contrast {c_src:.3f})")
        check("pasted mask is a single compact region inside the image", m2.sum() > 30 and ndimage.label(m2)[1] == 1)
        check("synthesized image stays in [0,1]", im2.min() >= 0 and im2.max() <= 1)
        forb = np.zeros_like(m2, bool)
        forb[m2 > 0] = True
        r3 = synthesize_case(X[i], Y[i], X[j], Y[j], np.random.default_rng(3), center=info["center"], forbid=forb)
        check("forbid map is respected", r3 is None or not ((r3[1] > 0) & forb).any())
    # selection
    E_fail = rng.normal(size=(5, 8))
    E_syn = np.vstack([E_fail[:1] + 0.05, E_fail[1:2] + 0.05, rng.normal(5, 1, size=(2, 8)), E_fail[2:3] + 0.05])
    dsc = np.array([0.1, 0.9, 0.1, 0.1, 0.2])
    keep, dist, thr = select_synthetic(E_syn, dsc, E_fail, delta=0.5, max_emb_dist=1.0)
    check("selection keeps close failing cases only", keep.tolist() == [True, False, False, False, True], str(keep.tolist()))
    keep2, _, _ = select_synthetic(E_syn, dsc, E_fail, delta=0.5, max_emb_dist=1.0, grad_score=np.array([1, 1, 1, 1, -1]))
    check("gradient-alignment filter removes negatively aligned cases", keep2.tolist() == [True, False, False, False, False])
    keep3, _, thr3 = select_synthetic(E_syn, dsc, E_fail, delta=0.5, emb_quantile=0.5)
    check("quantile rule keeps about half of the failing candidates", 1 <= keep3.sum() <= 3, f"(kept {keep3.sum()})")
    # certificate coverage: tau chosen on sel, certified on cert; lower bound must cover the TRUE gain
    delta, reps, nsel, ncert = 0.1, 300, 150, 150
    viol = 0
    cert_n = 0
    for r in range(reps):
        def draw(n):
            z = rng.random(n) < 0.15
            sc = np.where(z, rng.normal(1, 1, n), rng.normal(0, 1, n))
            L0 = np.where(z, rng.uniform(0.5, 1, n), rng.uniform(0, 0.1, n))
            Lt = np.where(z, L0 - rng.uniform(0, 0.4, n), L0 + rng.uniform(-0.02, 0.03, n))
            return dict(score=sc, L0=L0, Lt=np.clip(Lt, 0, 1))
        sel, cert = draw(nsel), draw(ncert)
        out = route_and_certify(sel, cert, K=20, delta=delta)
        big = draw(200000)
        true_g = (((big["score"] >= out["tau"]) * (big["L0"] - big["Lt"])).mean())
        viol += out["lower_bound"] > true_g
        cert_n += out["certified"]
    check("certificate coverage >= 1-delta over 300 repetitions", viol / reps <= delta, f"(violations {viol / reps:.3f})")
    print(f"      (certified in {cert_n / reps:.2f} of repetitions: valid but conservative at n={ncert})")
    # psi and disagreement
    sm = np.zeros((20, 20))
    sm[5:10, 5:10] = 1.0
    good = np.zeros((20, 20), np.uint8)
    good[5:10, 5:10] = 1
    wrong = np.zeros((20, 20), np.uint8)
    wrong[12:17, 12:17] = 1
    check("psi_surprise: high-surprise prediction scores lower risk than a wrong-place one",
          psi_surprise(sm, good) < 0.1 and psi_surprise(sm, wrong) > 0.9 and psi_surprise(sm, np.zeros((20, 20))) == 1.0)
    check("pairwise_disagreement: identical 0, disjoint 1", pairwise_disagreement([good, good, good]) == 0 and
          abs(pairwise_disagreement([good, wrong]) - 1.0) < 1e-6)
    # block masks
    bad = 0
    for _ in range(200):
        ctx, tg = sample_block_masks(8, rng)
        al = np.concatenate(tg)
        bad += (len(ctx) == 0) or (len(set(ctx) & set(al)) > 0) or any(len(t) == 0 for t in tg)
    check("JEPA masks: context and targets are disjoint and nonempty", bad == 0)
    print("\nUTILS SELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    ap.print_help()
