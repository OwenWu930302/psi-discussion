#!/usr/bin/env python3
"""
failure_diagnostics.py -- per-case failure diagnostics for the expert-tree method.

Computes, on a set of evaluation cases (use VALIDATION or TEST cases that were
NOT used to build the flagged training set):

  1. recall@k of the anchor's candidate regions  (is the lesion findable?)
       failure type per case:  "delineation" (rank-1 candidate covers the GT but Dice is low),
                               "wrong-choice" (GT covered only by a lower-ranked candidate),
                               "missed"       (no candidate covers the GT).
  2. gradient alignment with the flagged training failures (Prop. C1 in routing_theory.tex):
       rho_max   = max_i cos(g_x, g_i)
       rho_G     = cos(g_x, G),  G = sum_i w_i g_i
       A         = <g_x, G>                   (first-order gain per unit step; > 0 needed)
       gain_x_M  = A^2 / (2 ||G||^2)          (guaranteed gain at best step = gain_x_M / M)
       coverage  = sum_i w_i ||g_i|| cos(g_x, g_i)
     with an optional control: the same statistics against random non-flagged cases.
  3. AUROC (with bootstrap CI) of each flag feature for "true failure" (Dice < delta),
     TPR / FPR / precision at a threshold tau, and, if shape features are named, the
     detection ceiling nu and the within-V AUROCs (Prop. C4).

Two layers:
  * pure-numpy functions (this file) + CLI reading an .npz file
  * an optional PyTorch helper `extract_grads` to produce the gradient matrices.

NPZ format (all optional except probs and gts):
    probs         (N,H,W) float   anchor probability maps for evaluation cases
    gts           (N,H,W) {0,1}   ground-truth masks (same size as probs; resize first)
    preds         (N,H,W) {0,1}   binary predictions actually used (default: probs > 0.5)
    features      (N,F)   float   flag scores Psi_j (higher = riskier)
    feature_names (F,)    str
    grads_eval    (N,P)   float   per-case gradients of the evaluation cases
    grads_flag    (M,P)   float   per-case gradients of the flagged training failures
    weights_flag  (M,)    float   weights w_i (default 1)
    grads_ctrl    (K,P)   float   gradients of random non-flagged training cases (control)

Usage:
    python failure_diagnostics.py --npz cases.npz --out-dir out/ --delta 0.5 \
        --tau convex=0.3 --tau shadow=0.25 --shape-features convex genus
    python failure_diagnostics.py --selftest

TWO-MODEL ROUTING MODE (Part D of routing_theory.tex):  --two-model
  Compares two models A and B (e.g. U-KAN, H-SAM) from their predicted masks and
  decides, subset by subset, which model to use. Computes
    * per-case Dice loss of A and B, W = L_A - L_B, and d_J = Jaccard distance(pred_A, pred_B)
    * D_k (subset mean of W), E|W|, oracle gain 0.5(E|W| - |E W|), and the label-free ceiling E[d_J]
    * the safe-switching assignment of Theorem D4 (Hoeffding or empirical-Bernstein threshold t_k)
    * a cross-fitted (honest) fused risk vs the best single model, and the split certificate of Cor. D5
    * optional soft per-subset weights (Prop. D6) if probability maps are given
  NPZ keys:  gts (N,H,W), preds_a (N,H,W), preds_b (N,H,W) [binary masks, same size],
             features (N,F) + feature_names (F,)   [label-free subset features],
             subset_id (N,) [optional, instead of --bins], probs_a, probs_b (N,H,W) [optional]
  A built-in feature named "dJ" (Jaccard disagreement of the two predictions) can be used in --bins;
  a bin whose upper cut is s gets the provable range c = min(1, 2 s)  (Cor. D4').
  Example:
    python failure_diagnostics.py --two-model --npz two.npz --bins dJ=0.05,0.15 --bins convex=q3 \
        --default B --alpha 0.1 --bound hoeffding --cv 5
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy import ndimage
from scipy.stats import rankdata


# ----------------------------------------------------------------------------
# basic metrics
# ----------------------------------------------------------------------------
# [註解] Dice = 2|A∩B| / (|A|+|B|)，兩個二值遮罩的重疊程度（0–1）。
def dice(a, b, eps=1e-8):
    a = np.asarray(a).astype(bool)
    b = np.asarray(b).astype(bool)
    return float(2.0 * (a & b).sum() / (a.sum() + b.sum() + eps))


# ----------------------------------------------------------------------------
# 1. candidates and recall@k
# ----------------------------------------------------------------------------
# [註解] 第 1 部分：腫瘤找不找得到。
# [註解] 候選 = 機率 > cand_thr（0.2）的連通區塊，依 score（預設區塊內最高機率）由高到低排名；
# [註解] 回傳第一個蓋到 ≥ hit_frac（30%）標註面積的候選名次（從 1 起算），都沒有則回傳 ∞。
def gt_rank(prob, gt, cand_thr=0.2, score="max", hit_frac=0.3):
    """1-based rank of the first candidate region that covers >= hit_frac of the GT area.

    Candidates are connected components of (prob > cand_thr), ranked by `score`
    ('max', 'sum' or 'mean' of the probability inside the component).
    Returns np.inf if there is no such candidate (lesion invisible at cand_thr).
    """
    gt = np.asarray(gt).astype(bool)
    if gt.sum() == 0:
        return np.inf
    lab, n = ndimage.label(prob > cand_thr)
    if n == 0:
        return np.inf
    idx = np.arange(1, n + 1)
    fn = {"max": ndimage.maximum, "sum": ndimage.sum, "mean": ndimage.mean}[score]
    scores = np.asarray(fn(prob, lab, idx), dtype=float)
    cover = np.asarray(ndimage.sum(gt.astype(float), lab, idx)) / gt.sum()
    for r, j in enumerate(np.argsort(-scores, kind="stable"), start=1):
        if cover[j] >= hit_frac:
            return float(r)
    return np.inf


# [註解] 前 k 名候選內找得到腫瘤的比例（名次 ≤ k 的影像比例），k = 1、2、3、5。
def recall_at_k(ranks, ks=(1, 2, 3, 5)):
    ranks = np.asarray(ranks, dtype=float)
    return {int(k): float(np.mean(ranks <= k)) if len(ranks) else float("nan") for k in ks}


# [註解] 失敗（Dice < delta）影像的類型：
# [註解]   名次 1 → delineation（位置對、範圍錯）；名次 ≥ 2 → wrong-choice（選錯區塊）；
# [註解]   名次 ∞ → missed（候選中沒有腫瘤）；不是失敗 → ok。
def failure_type(rank, is_failure):
    if not is_failure:
        return "ok"
    if np.isinf(rank):
        return "missed"
    return "delineation" if rank == 1 else "wrong-choice"


# ----------------------------------------------------------------------------
# 2. gradient alignment (Prop. C1)
# ----------------------------------------------------------------------------
# [註解] 第 2 部分：梯度對齊（加權訓練能不能幫到這張測試影像）。
# [註解] g_eval：測試影像的梯度（每張一列）；g_flag：加權清單的梯度；w：權重（預設 1）。
# [註解] rho_max = 與清單中最像單張的 cos；nn_index = 最像的是清單第幾張；
# [註解] G = Σ w_i g_i；rho_G = cos(g_x, G)；A = <g_x, G>，A > 0 表示朝 G 走一小步這張的 loss 會下降；
# [註解] gain_x_M = A^2 / (2||G||^2)（只在 A > 0 時），最佳步長下保證的 loss 下降量（再除以 M）；
# [註解] coverage = Σ w_i ||g_i|| cos(g_x, g_i)，清單整體對這張的覆蓋程度。
def alignment(g_eval, g_flag, w=None):
    """Alignment of evaluation-case gradients with flagged-training-failure gradients.

    g_eval: (m,P), g_flag: (n,P), w: (n,) non-negative weights.
    Evaluate on cases NOT in the flagged set (otherwise the self-term dominates).
    """
    g_eval = np.asarray(g_eval, float)
    g_flag = np.asarray(g_flag, float)
    w = np.ones(len(g_flag)) if w is None else np.asarray(w, float)
    ne = np.linalg.norm(g_eval, axis=1) + 1e-12
    nf = np.linalg.norm(g_flag, axis=1) + 1e-12
    cos = (g_eval / ne[:, None]) @ (g_flag / nf[:, None]).T          # (m,n)
    G = (w[:, None] * g_flag).sum(0)
    nG = np.linalg.norm(G) + 1e-12
    A = g_eval @ G
    return dict(
        rho_max=cos.max(1),
        nn_index=cos.argmax(1),
        rho_G=A / (ne * nG),
        A=A,
        gain_x_M=A ** 2 / (2.0 * nG ** 2) * (A > 0),   # guaranteed gain = this / M, only if A>0
        coverage=(cos * (w * nf)[None, :]).sum(1),
    )


# ----------------------------------------------------------------------------
# 3. flag quality (AUROC, threshold stats, detection ceiling)
# ----------------------------------------------------------------------------
# [註解] 第 3 部分：Ψ 偵測失敗的能力。
# [註解] AUROC（Mann-Whitney 排名法）：隨機挑一張失敗與一張非失敗，失敗分數較高的機率。
def auroc(score, label):
    """Mann-Whitney AUROC with mid-ranks. Higher score = more likely failure."""
    s = np.asarray(score, float)
    y = np.asarray(label).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


# [註解] AUROC 的 95% 信賴區間：失敗、非失敗兩組各自重抽 B（1,000）次 bootstrap，取 2.5% 與 97.5% 分位數。
def auroc_ci(score, label, B=1000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    s = np.asarray(score, float)
    y = np.asarray(label).astype(bool)
    pos, neg = np.where(y)[0], np.where(~y)[0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan")
    vals = []
    for _ in range(B):
        ii = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(auroc(s[ii], y[ii]))
    return tuple(float(v) for v in np.quantile(vals, [alpha / 2, 1 - alpha / 2]))


# [註解] 門檻 tau 下（分數 > tau 即標記）的 TPR（抓到的失敗比例）、FPR（誤報率）、precision、標記張數。
def flag_stats(score, label, tau):
    s = np.asarray(score, float)
    y = np.asarray(label).astype(bool)
    f = s > tau
    tp, fp = int((f & y).sum()), int((f & ~y).sum())
    fn, tn = int((~f & y).sum()), int((~f & ~y).sum())
    return dict(tau=float(tau), tpr=tp / max(tp + fn, 1), fpr=fp / max(fp + tn, 1),
                precision=tp / max(tp + fp, 1), n_flagged=int(f.sum()))


# [註解] 沒給門檻時用：在同一份資料上找 TPR − FPR 最大的門檻（會偏樂觀）。
def youden_tau(score, label):
    """Threshold maximizing TPR-FPR on THIS data (optimistic; use validation data)."""
    s = np.asarray(score, float)
    best, bt = -np.inf, float(np.min(s)) - 1.0
    for t in np.concatenate([[np.min(s) - 1.0], np.unique(s)]):
        st = flag_stats(s, label, t)
        if st["tpr"] - st["fpr"] > best:
            best, bt = st["tpr"] - st["fpr"], float(t)
    return bt


# ----------------------------------------------------------------------------
# optional PyTorch helper for per-case gradients (needs torch; not used by the CLI selftest)
# ----------------------------------------------------------------------------
# [註解] PyTorch 輔助：逐張影像算 loss 對指定參數的梯度並攤平成一列。
# [註解] param_filter 選參數；沒給時用最後 last_n（2）個參數張量。proj_dim 可用隨機投影降維。
# [註解] 回傳 (影像數, 參數數) 的陣列，給 analyse 的 grads_eval / grads_flag / grads_ctrl 使用。
def extract_grads(model, loss_fn, loader, device="cuda", param_filter=None, last_n=2,
                  proj_dim=None, seed=0):
    """Per-case flattened gradients of the loss w.r.t. a subset of parameters.

    loader yields (x, y) with batch size 1 (or any size; processed case by case).
    param_filter: callable(name)->bool selecting parameters (e.g. lambda n: 'decoder' in n);
                  if None, the last `last_n` trainable parameter tensors are used.
    proj_dim: optional Gaussian random projection to this dimension (preserves inner
              products in expectation) to save memory. Use the SAME seed for all calls
              so flagged / evaluation / control gradients live in the same space.
    loss_fn(logits, y) must return a scalar (use the same loss as training).
    Returns a float32 numpy array (num_cases, P).
    """
    import torch
    model.eval()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for n, p in named if param_filter(n)] if param_filter else [p for _, p in named][-last_n:]
    P = sum(p.numel() for p in params)
    proj = None
    if proj_dim is not None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        proj = (torch.randn(P, proj_dim, generator=gen) / proj_dim ** 0.5).to(device)
    out = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        for k in range(x.shape[0]):
            model.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[k:k + 1]), y[k:k + 1])
            grads = torch.autograd.grad(loss, params)
            flat = torch.cat([g.reshape(-1) for g in grads])
            if proj is not None:
                flat = flat @ proj
            out.append(flat.detach().float().cpu().numpy())
    return np.stack(out)


# ----------------------------------------------------------------------------
# main analysis
# ----------------------------------------------------------------------------
# [註解] 主流程，依 npz 內有的資料執行三部分：
# [註解]   1. 每張的 Dice、是否失敗、候選名次、失敗類型、標註內最高機率；recall@k；
# [註解]   2. 有 grads_eval、grads_flag 時算梯度對齊；有 grads_ctrl 時從中隨機抽與清單同樣張數當對照（權重 1）；
# [註解]   3. 有 features 時算每個 Ψ 的 AUROC、信賴區間、門檻統計、各失敗類型被抓到的比例；
# [註解]      有 shape_features 時算偵測上限（形狀 Ψ 標到多少失敗、沒被標到的影像中各 Ψ 的 AUROC）。
# [註解] 回傳 rows（每張一列的欄位）與 summary（彙總）。
def analyse(d, delta=0.5, ks=(1, 2, 3, 5), cand_thr=0.2, score="max", hit_frac=0.3,
            taus=None, shape_features=None, gamma_over_delta=None, seed=0):
    taus = taus or {}
    probs, gts = np.asarray(d["probs"]), np.asarray(d["gts"])
    preds = np.asarray(d["preds"]) if "preds" in d else (probs > 0.5)
    N = len(probs)
    dsc = np.array([dice(preds[i], gts[i]) for i in range(N)])
    is_fail = dsc < delta
    ranks = np.array([gt_rank(probs[i], gts[i], cand_thr, score, hit_frac) for i in range(N)])
    ftype = [failure_type(ranks[i], is_fail[i]) for i in range(N)]
    gt_maxp = np.array([probs[i][gts[i].astype(bool)].max() if gts[i].any() else np.nan for i in range(N)])

    rows = {"case": np.arange(N), "dice": dsc, "is_failure": is_fail.astype(int),
            "gt_rank": ranks, "failure_type": ftype, "gt_max_prob": gt_maxp}
    summary = {"n_cases": int(N), "n_failures": int(is_fail.sum()), "delta": delta}

    # 1. recall@k
    summary["failure_types"] = {t: int(sum(1 for x in ftype if x == t))
                                for t in ("delineation", "wrong-choice", "missed")}
    summary["recall_at_k_on_failures"] = recall_at_k(ranks[is_fail], ks)
    summary["recall_at_k_on_all"] = recall_at_k(ranks, ks)

    # 2. gradient alignment
    if "grads_eval" in d and "grads_flag" in d:
        al = alignment(d["grads_eval"], d["grads_flag"], d.get("weights_flag"))
        for k, v in al.items():
            rows[k] = v
        summary["alignment_on_failures"] = {
            k: float(np.mean(al[k][is_fail])) if is_fail.any() else float("nan")
            for k in ("rho_max", "rho_G", "A", "gain_x_M", "coverage")}
        summary["frac_failures_with_A_positive"] = float(np.mean(al["A"][is_fail] > 0)) if is_fail.any() else float("nan")
        summary["frac_failures_with_rho_max_positive"] = float(np.mean(al["rho_max"][is_fail] > 0)) if is_fail.any() else float("nan")
        if "grads_ctrl" in d:
            # control: random non-flagged cases as the 'training set' (same size as flagged set)
            rng = np.random.default_rng(seed)
            gc = np.asarray(d["grads_ctrl"])
            sel = rng.choice(len(gc), size=min(len(gc), len(d["grads_flag"])), replace=False)
            ac = alignment(d["grads_eval"], gc[sel])
            summary["control_alignment_on_failures"] = {
                k: float(np.mean(ac[k][is_fail])) if is_fail.any() else float("nan")
                for k in ("rho_max", "rho_G", "A")}

    # 3. flag quality
    if "features" in d:
        F = np.asarray(d["features"], float)
        names = [str(x) for x in d.get("feature_names", [f"f{j}" for j in range(F.shape[1])])]
        feat = {}
        for j, nm in enumerate(names):
            lo, hi = auroc_ci(F[:, j], is_fail, seed=seed)
            tau = taus.get(nm)
            used_youden = tau is None
            if used_youden:
                tau = youden_tau(F[:, j], is_fail)
            st = flag_stats(F[:, j], is_fail, tau)
            st["tau_source"] = "youden (in-sample, optimistic)" if used_youden else "given"
            e = dict(auroc=auroc(F[:, j], is_fail), auroc_ci95=[lo, hi], **st)
            if gamma_over_delta is not None and st["precision"] < 1:
                odds = st["precision"] / (1 - st["precision"])
                e["breakeven_ok"] = bool(odds > gamma_over_delta)
            # which failure types does this flag catch?
            fl = F[:, j] > tau
            e["tpr_by_failure_type"] = {t: (float(fl[np.array(ftype) == t].mean()) if any(x == t for x in ftype) else None)
                                        for t in ("delineation", "wrong-choice", "missed")}
            feat[nm] = e
            rows["flag_" + nm] = fl.astype(int)
        summary["features"] = feat

        # detection ceiling (Prop. C4)
        if shape_features:
            idx = [names.index(n) for n in shape_features]
            miss = [n for n in shape_features if n not in taus]
            if miss:
                raise ValueError(f"--shape-features need --tau for: {miss}")
            flagged_any = np.any(np.stack([F[:, j] > taus[names[j]] for j in idx], 1), 1)
            inV = ~flagged_any
            ceil = {"nu_TPR_of_shape_flags": float(flagged_any[is_fail].mean()) if is_fail.any() else float("nan"),
                    "FPR_of_shape_flags": float(flagged_any[~is_fail].mean()) if (~is_fail).any() else float("nan"),
                    "n_failures_inside_V": int((is_fail & inV).sum()),
                    "n_nonfailures_inside_V": int((~is_fail & inV).sum()),
                    "auroc_within_V": {}}
            for j, nm in enumerate(names):
                ceil["auroc_within_V"][nm] = auroc(F[inV, j], is_fail[inV]) if inV.sum() else float("nan")
            summary["detection_ceiling"] = ceil
    return rows, summary


# [註解] 寫出 per_case.csv（每張一列）與 summary.json（彙總），並印出 summary。
def _write_outputs(rows, summary, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    keys = list(rows.keys())
    with open(os.path.join(out_dir, "per_case.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for i in range(len(rows["case"])):
            w.writerow([f"{rows[k][i]:.6g}" if isinstance(rows[k][i], (float, np.floating)) else rows[k][i] for k in keys])
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    print(json.dumps(summary, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o)))
    print(f"\nwrote {out_dir}/per_case.csv and {out_dir}/summary.json")


# ----------------------------------------------------------------------------
# self-test on synthetic data with known answers
# ----------------------------------------------------------------------------
# [註解] 自我測試用：在影像上畫半徑 r 的圓形區塊。
def _blob(shape, c, r):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return ((yy - c[0]) ** 2 + (xx - c[1]) ** 2) <= r * r


# [註解] 自我測試用：產生答案已知的合成資料，
# [註解]   候選名次事先設定（1、2、3、∞）；一個有用的特徵、一個無用的特徵；
# [註解]   一半測試影像的梯度與清單同方向、另一半正交；另有隨機對照梯度。
def _synthetic(seed=0, n=240, hw=64, p=300, n_flag=30, sig=6.0):
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    slots = [(16, 16), (16, 48), (48, 16), (48, 48)]
    probs = np.zeros((n, hw, hw)); gts = np.zeros((n, hw, hw), bool)
    planned = []
    for i in range(n):
        order = rng.permutation(4)
        gt_c, others = slots[order[0]], [slots[j] for j in order[1:]]
        gts[i] = _blob((hw, hw), gt_c, 6)
        if rng.random() < 0.4:                       # failure
            r = rng.choice([2, 3, np.inf], p=[0.4, 0.3, 0.3])
            if np.isinf(r):
                probs[i][gts[i]] = 0.1               # below cand_thr -> missed
                probs[i][_blob((hw, hw), others[0], 6)] = 0.9
            else:
                probs[i][gts[i]] = 0.45
                for k in range(int(r) - 1):
                    probs[i][_blob((hw, hw), others[k], 6)] = 0.9 - 0.1 * k
            planned.append(r)
        else:                                        # success (+ one weak distractor)
            probs[i][gts[i]] = 0.95
            probs[i][_blob((hw, hw), others[0], 6)] = 0.3
            planned.append(0)
    is_fail = np.array(planned) != 0
    # flag features with known AUROC: A informative (shift 1), B uninformative
    fa = rng.normal(0, 1, n) + 1.0 * is_fail
    fb = rng.normal(0, 1, n)
    feats = np.stack([fa, fb], 1)
    # gradients: failures of 'aligned' type share direction u; other failures use orthogonal v
    u = rng.normal(size=p); u /= np.linalg.norm(u)
    v = rng.normal(size=p); v -= v @ u * u; v /= np.linalg.norm(v)
    g_flag = sig * u + rng.normal(size=(n_flag, p))
    aligned = rng.random(n) < 0.5
    g_eval = np.where(aligned[:, None], sig * u, sig * v) + rng.normal(size=(n, p))
    g_ctrl = rng.normal(size=(100, p))
    exp_cos = (sig * sig * n_flag) / (np.sqrt(sig ** 2 + p) * np.sqrt(n_flag ** 2 * sig ** 2 + n_flag * p))
    d = dict(probs=probs, gts=gts, features=feats, feature_names=np.array(["informative", "noise"]),
             grads_eval=g_eval, grads_flag=g_flag, grads_ctrl=g_ctrl)
    truth = dict(planned=np.array(planned), aligned=aligned, exp_cos=exp_cos,
                 exp_auc=float(norm.cdf(1.0 / np.sqrt(2))))
    return d, truth


# [註解] 自我測試：用合成資料檢查 10 項結果是否等於預設答案，全部通過印出 SELFTEST PASSED。
def selftest():
    d, t = _synthetic()
    rows, s = analyse(d, delta=0.5, taus={"informative": 0.5, "noise": 0.5})
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")

    fail = t["planned"] != 0
    exp_r = {k: float(np.mean(np.isin(t["planned"][fail], [r for r in (1, 2, 3, 5) if r <= k]))) for k in (1, 2, 3, 5)}
    got = s["recall_at_k_on_failures"]
    check("recall@k matches planned ranks", all(abs(got[k] - exp_r[k]) < 1e-9 for k in got), f"(got {got}, expected {exp_r})")
    check("failure count", s["n_failures"] == int(fail.sum()))
    ft = s["failure_types"]
    check("failure types (wrong-choice / missed)",
          ft["wrong-choice"] == int(np.isin(t["planned"], [2, 3]).sum()) and ft["missed"] == int(np.isinf(t["planned"]).sum()),
          f"{ft}")
    a = s["features"]["informative"]; b = s["features"]["noise"]
    check("AUROC informative ~ Phi(1/sqrt2)", abs(a["auroc"] - t["exp_auc"]) < 0.08 and a["auroc_ci95"][0] <= t["exp_auc"] <= a["auroc_ci95"][1],
          f"({a['auroc']:.3f} vs {t['exp_auc']:.3f}, CI {a['auroc_ci95'][0]:.3f}-{a['auroc_ci95'][1]:.3f})")
    check("AUROC noise ~ 0.5", b["auroc_ci95"][0] <= 0.5 <= b["auroc_ci95"][1], f"({b['auroc']:.3f})")
    al = rows["rho_G"]; al_aligned = al[t["aligned"]].mean(); al_orth = al[~t["aligned"]].mean()
    check("rho_G aligned ~ analytic cosine", abs(al_aligned - t["exp_cos"]) < 0.05, f"({al_aligned:.3f} vs {t['exp_cos']:.3f})")
    check("rho_G orthogonal ~ 0", abs(al_orth) < 0.05, f"({al_orth:.3f})")
    check("A>0 only for aligned cases (mostly)", np.mean(rows["A"][t["aligned"]] > 0) > 0.95 and 0.3 < np.mean(rows["A"][~t["aligned"]] > 0) < 0.7)
    check("control rho_max below flagged rho_max", s["control_alignment_on_failures"]["rho_G"] < s["alignment_on_failures"]["rho_G"],
          f"({s['control_alignment_on_failures']['rho_G']:.3f} < {s['alignment_on_failures']['rho_G']:.3f})")
    # detection ceiling: shape feature = 'noise' (uninformative) -> within-V AUROC about 0.5
    rows2, s2 = analyse(d, delta=0.5, taus={"informative": 0.5, "noise": 1.0}, shape_features=["noise"])
    c = s2["detection_ceiling"]
    check("detection ceiling reported", 0 <= c["nu_TPR_of_shape_flags"] <= 1 and c["n_failures_inside_V"] > 0,
          f"(nu={c['nu_TPR_of_shape_flags']:.2f}, within-V AUROC informative={c['auroc_within_V']['informative']:.2f})")
    print("\nSELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# ----------------------------------------------------------------------------
# TWO-MODEL ROUTING (Part D of routing_theory.tex)
# ----------------------------------------------------------------------------
def jaccard_distance(a, b):
    """d_J(a,b) = 1 - |a & b| / |a | b|, with d_J(empty, empty) = 0. A metric on sets."""
    a = np.asarray(a).astype(bool)
    b = np.asarray(b).astype(bool)
    u = (a | b).sum()
    return 0.0 if u == 0 else float(1.0 - (a & b).sum() / u)


def parse_bins(items, features):
    """'name=c1,c2,...' (cut points) or 'name=qN' (N equal-frequency bins) -> [(name, cuts)]."""
    specs = []
    for it in items:
        name, val = it.split("=", 1)
        if name not in features:
            raise ValueError(f"unknown feature '{name}' (available: {sorted(features)})")
        if val.startswith("q"):
            q = int(val[1:])
            cuts = np.unique(np.quantile(np.asarray(features[name], float), np.arange(1, q) / q))
        else:
            cuts = np.array(sorted(float(v) for v in val.split(",")))
        specs.append((name, cuts))
    return specs


def make_subsets(features, specs, n):
    """Bins are (-inf,c1], (c1,c2], ..., (cm,inf); cross product over specs.

    Returns sid (N,), labels, and dj_upper (upper edge of the 'dJ' bin, inf if none),
    which gives the provable range c_k = min(1, 2*dj_upper) (Cor. D4').
    """
    if not specs:
        return np.zeros(n, int), ["all"], [np.inf]
    key = np.stack([np.digitize(np.asarray(features[nm], float), cuts, right=True) for nm, cuts in specs], 1)
    uniq, sid = np.unique(key, axis=0, return_inverse=True)
    sid = np.asarray(sid).reshape(-1)
    labels, dj_up = [], []
    for row in uniq:
        parts, up = [], np.inf
        for (nm, cuts), b in zip(specs, row):
            lo = "-inf" if b == 0 else f"{cuts[b - 1]:g}"
            hi = "inf" if b == len(cuts) else f"{cuts[b]:g}"
            parts.append(f"{nm} in ({lo},{hi}]")
            if nm == "dJ" and b < len(cuts):
                up = min(up, float(cuts[b]))
        labels.append(" & ".join(parts))
        dj_up.append(up)
    return sid, labels, dj_up


def switch_threshold(u, c, K, alpha, bound):
    """t_k of Theorem D4. u = gain of switching default->alternative on subset k, |u| <= c."""
    n = len(u)
    if bound == "none":
        return 0.0                                   # plug-in rule (winner's-curse biased)
    if n < 2:
        return float("inf")
    if bound == "hoeffding":
        return float(c * np.sqrt(2.0 * np.log(K / alpha) / n))
    if bound == "bernstein":                         # Maurer & Pontil (2009) Thm 4 rescaled to [-c, c]
        L = np.log(2.0 * K / alpha)
        return float(np.sqrt(2.0 * np.var(u, ddof=1) * L / n) + 14.0 * c * L / (3.0 * (n - 1)))
    raise ValueError(bound)


def assign_switches(u, sid, K, c, alpha, bound, min_n):
    """Per-subset decision: switch iff mean(u) > t_k. Subsets with n < min_n are never switched."""
    out = []
    for k in range(K):
        m = sid == k
        n = int(m.sum())
        if n < min_n:
            out.append(dict(n=n, uhat=float(u[m].mean()) if n else float("nan"), t=float("inf"), switch=False))
            continue
        uh = float(u[m].mean())
        t = switch_threshold(u[m], float(c[k]), K, alpha, bound)
        out.append(dict(n=n, uhat=uh, t=t, switch=bool(uh > t)))
    return out


def _default_model(LA, LB, default):
    return default if default in ("A", "B") else ("A" if LA.mean() <= LB.mean() else "B")


def crossfit(LA, LB, sid, K, c, folds, alpha, bound, min_n, default, seed):
    """Honest estimate: the assignment for each fold is chosen on the other folds only."""
    N = len(LA)
    fold = np.random.default_rng(seed).permutation(N) % folds
    safe, plug, best = np.empty(N), np.empty(N), np.empty(N)
    for f in range(folds):
        tr, te = fold != f, fold == f
        d = _default_model(LA[tr], LB[tr], default)
        Ld, Lalt = (LA, LB) if d == "A" else (LB, LA)
        u = Ld - Lalt
        for tgt, bd in ((safe, bound), (plug, "none")):
            sw = np.array([x["switch"] for x in assign_switches(u[tr], sid[tr], K, c, alpha, bd, min_n)])
            tgt[te] = np.where(sw[sid[te]], Lalt[te], Ld[te])
        best[te] = Ld[te]
    return safe, plug, best


def split_certify(LA, LB, sid, K, c, alpha, bound, min_n, default, frac, seed):
    """Cor. D5: choose the switch set on one part, certify the total gain on the other."""
    N = len(LA)
    perm = np.random.default_rng(seed).permutation(N)
    n1 = int(frac * N)
    i1, i2 = perm[:n1], perm[n1:]
    d = _default_model(LA[i1], LB[i1], default)
    Ld, Lalt = (LA, LB) if d == "A" else (LB, LA)
    u = Ld - Lalt
    dec = assign_switches(u[i1], sid[i1], K, c, alpha, bound, min_n)
    sw = np.array([x["switch"] for x in dec])
    if not sw.any():
        return dict(default=d, switched=[], G_hat=0.0, G_lower_bound=0.0, n_certify=int(len(i2)), certified=False)
    cstar = float(max(c[k] for k in np.where(sw)[0]))
    g = np.where(sw[sid[i2]], u[i2], 0.0)
    lb = float(g.mean() - cstar * np.sqrt(2.0 * np.log(1.0 / alpha) / len(i2)))
    return dict(default=d, switched=[int(k) for k in np.where(sw)[0]], G_hat=float(g.mean()),
                G_lower_bound=lb, n_certify=int(len(i2)), certified=bool(lb > 0))


def soft_brier(pa, pb, gt, sid, K):
    """Prop. D6 (in-sample): per-subset Brier risks, ambiguity, optimal lambda_A, soft vs hard risk."""
    out = []
    for k in range(K):
        m = sid == k
        if not m.any():
            out.append(None)
            continue
        a, b, y = (np.asarray(x[m], float) for x in (pa, pb, gt))
        RA, RB, amb = ((a - y) ** 2).mean(), ((b - y) ** 2).mean(), ((a - b) ** 2).mean()
        lam = 0.5 if amb <= 0 else float(np.clip((RB - RA + amb) / (2 * amb), 0, 1))
        out.append(dict(R_A=float(RA), R_B=float(RB), ambiguity=float(amb), lambda_A=lam,
                        R_soft=float(((lam * a + (1 - lam) * b - y) ** 2).mean()),
                        R_hard_best=float(min(RA, RB)), soft_strictly_better=bool(abs(RA - RB) < amb)))
    return out


def _boot_ci_mean(x, B=1000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float("nan"), float("nan")]
    idx = np.random.default_rng(seed).integers(0, len(x), (B, len(x)))
    return [float(v) for v in np.quantile(x[idx].mean(1), [alpha / 2, 1 - alpha / 2])]


def analyse_two_models(d, bins=None, default="auto", alpha=0.1, bound="hoeffding", c_assume=1.0,
                       cv=5, min_n=20, split_frac=0.5, seed=0):
    from scipy.stats import wilcoxon
    gts = np.asarray(d["gts"]).astype(bool)
    pa, pb = np.asarray(d["preds_a"]).astype(bool), np.asarray(d["preds_b"]).astype(bool)
    N = len(gts)
    LA = np.array([1.0 - dice(pa[i], gts[i]) for i in range(N)])
    LB = np.array([1.0 - dice(pb[i], gts[i]) for i in range(N)])
    dJ = np.array([jaccard_distance(pa[i], pb[i]) for i in range(N)])
    jA = np.array([jaccard_distance(pa[i], gts[i]) for i in range(N)])
    jB = np.array([jaccard_distance(pb[i], gts[i]) for i in range(N)])
    W = LA - LB

    features = {}
    if "features" in d:
        F = np.asarray(d["features"], float)
        names = [str(x) for x in d.get("feature_names", [f"f{j}" for j in range(F.shape[1])])]
        features = {nm: F[:, j] for j, nm in enumerate(names)}
    features["dJ"] = dJ
    if "subset_id" in d:
        uq, sid = np.unique(np.asarray(d["subset_id"]), return_inverse=True)
        sid = np.asarray(sid).reshape(-1)
        labels, dj_up = [f"subset {u}" for u in uq], [np.inf] * len(uq)
    else:
        sid, labels, dj_up = make_subsets(features, parse_bins(bins or [], features), N)
    K = len(labels)
    c = np.array([min(1.0, c_assume, 2.0 * u) if np.isfinite(u) else min(1.0, c_assume) for u in dj_up])

    # ---- pooled / paired statistics and the label-free ceiling (Prop. D3)
    try:
        wp = float(wilcoxon(W).pvalue)
    except ValueError:
        wp = float("nan")
    oracle = 0.5 * (np.abs(W).mean() - abs(W.mean()))
    summary = dict(
        n_cases=int(N), n_subsets=int(K), alpha=alpha, bound=bound,
        range_assumption_used=bool(c_assume < 1.0),
        pooled=dict(mean_dice_A=float(1 - LA.mean()), mean_dice_B=float(1 - LB.mean()),
                    mean_W_lossA_minus_lossB=float(W.mean()), W_ci95=_boot_ci_mean(W, seed=seed), wilcoxon_p=wp,
                    E_abs_W=float(np.abs(W).mean()), oracle_gain_case_level=float(oracle),
                    mean_dJ=float(dJ.mean()), label_free_ceiling_E_dJ=float(dJ.mean()),
                    ceiling_holds=bool(oracle <= dJ.mean() + 1e-9),
                    violations_jaccard=int((np.abs(jA - jB) > dJ + 1e-9).sum()),
                    violations_dice=int((np.abs(W) > 2 * dJ + 1e-6).sum())))

    # ---- subset table and safe-switching assignment (Thm D4); default chosen on all data (in-sample)
    dflt = _default_model(LA, LB, default)
    Ld, Lalt = (LA, LB) if dflt == "A" else (LB, LA)
    u = Ld - Lalt
    dec = assign_switches(u, sid, K, c, alpha, bound, min_n)
    sw = np.array([x["switch"] for x in dec])
    table = []
    for k in range(K):
        m = sid == k
        table.append(dict(subset=labels[k], n=int(m.sum()), p=float(m.mean()),
                          D_k=float(W[m].mean()) if m.any() else float("nan"),
                          sd_W=float(W[m].std(ddof=1)) if m.sum() > 1 else float("nan"),
                          mean_dJ=float(dJ[m].mean()) if m.any() else float("nan"),
                          c_k=float(c[k]), t_k=dec[k]["t"], gain_of_switching=dec[k]["uhat"],
                          switch_to_alternative=dec[k]["switch"],
                          certified_gain_lower_bound=(dec[k]["uhat"] - dec[k]["t"]) if dec[k]["switch"] else None,
                          better_by_plugin="A" if m.any() and W[m].mean() < 0 else "B"))
    summary["default_model_in_sample"] = dflt
    summary["subsets"] = table
    summary["safe_assignment"] = dict(
        default=dflt, alternative="B" if dflt == "A" else "A",
        switched_subsets=[labels[k] for k in np.where(sw)[0]],
        statement=("With probability >= 1-alpha every switched subset is truly better on the alternative model "
                   "and the fused rule is not worse than the default (Thm D4); needs a default chosen independently "
                   "of this sample, so treat the in-sample default as indicative.") if sw.any() else
                  "No subset passes the safe threshold: keep the default model (or collect more cases).")
    p = np.array([t["p"] for t in table])
    Dk = np.array([t["D_k"] for t in table])
    ok = ~np.isnan(Dk)
    RAk = np.array([LA[sid == k].mean() if (sid == k).any() else np.nan for k in range(K)])
    RBk = np.array([LB[sid == k].mean() if (sid == k).any() else np.nan for k in range(K)])
    summary["in_sample_OPTIMISTIC"] = dict(
        risk_A=float(LA.mean()), risk_B=float(LB.mean()),
        plugin_partition_gain=float(0.5 * ((p[ok] * np.abs(Dk[ok])).sum() - abs((p[ok] * Dk[ok]).sum()))),
        risk_plugin_best_per_subset=float((p[ok] * np.minimum(RAk[ok], RBk[ok])).sum()),
        risk_safe_rule=float(np.where(sw[sid], Lalt, Ld).mean()))

    # ---- honest estimates
    if cv and cv >= 2:
        safe, plug, best = crossfit(LA, LB, sid, K, c, cv, alpha, bound, min_n, default, seed)
        summary["cross_fitted"] = dict(
            folds=cv, risk_best_single=float(best.mean()), risk_safe_rule=float(safe.mean()),
            risk_plugin_rule=float(plug.mean()),
            gain_safe_vs_best_single=float((best - safe).mean()), gain_safe_ci95=_boot_ci_mean(best - safe, seed=seed),
            gain_plugin_vs_best_single=float((best - plug).mean()), gain_plugin_ci95=_boot_ci_mean(best - plug, seed=seed),
            note="best_single = in-fold better pooled model (or the --default model); plug-in = switch where the "
                 "subset mean favors the alternative, no safeguard.")
    if 0 < split_frac < 1:
        summary["split_certificate"] = split_certify(LA, LB, sid, K, c, alpha, bound, min_n, default, split_frac, seed)
    if "probs_a" in d and "probs_b" in d:
        summary["soft_fusion_brier_in_sample"] = {labels[k]: v for k, v in
                                                  enumerate(soft_brier(np.asarray(d["probs_a"]), np.asarray(d["probs_b"]),
                                                                       gts, sid, K))}
    rows = {"case": np.arange(N), "dice_a": 1 - LA, "dice_b": 1 - LB, "W_lossA_minus_lossB": W, "dJ_ab": dJ,
            "subset": sid, "switch_to_alt_insample": sw[sid].astype(int), "fused_dice_insample": 1 - np.where(sw[sid], Lalt, Ld)}
    return rows, summary


# ---- self-test for the two-model mode
def _disk(c, r, hw=64):
    yy, xx = np.ogrid[:hw, :hw]
    return (yy - c[0]) ** 2 + (xx - c[1]) ** 2 <= r * r


def _planted(n=1600, seed=0, good=(0.0, 1.0), bad=(5.0, 7.0)):
    """Disk lesions. Subset f<=0.5: A good, B bad; subset f>0.5: reverse (Dice gap about 0.3)."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(size=n)
    gts = np.zeros((n, 64, 64), bool)
    pa, pb = np.zeros_like(gts), np.zeros_like(gts)

    def shifted(s):
        ang = rng.uniform(0, 2 * np.pi)
        return _disk((32 + s * np.sin(ang), 32 + s * np.cos(ang)), 10)
    for i in range(n):
        gts[i] = _disk((32, 32), 10)
        a_good = f[i] <= 0.5
        pa[i] = shifted(rng.uniform(*(good if a_good else bad)))
        pb[i] = shifted(rng.uniform(*(bad if a_good else good)))
    return dict(gts=gts, preds_a=pa, preds_b=pb, features=f[:, None], feature_names=np.array(["f"]))


def selftest_two_model():
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")

    rng = np.random.default_rng(1)
    # (1) Prop D1: closed form equals direct computation; D2: refinement monotone
    n = 4000
    sid = rng.integers(0, 4, n)
    LA = rng.uniform(0, 0.2, n) + np.array([0.0, 0.05, -0.05, 0.0])[sid]
    LB = rng.uniform(0, 0.2, n)

    def gain_closed(sid_):
        ks = np.unique(sid_)
        p = np.array([(sid_ == k).mean() for k in ks])
        D = np.array([(LA - LB)[sid_ == k].mean() for k in ks])
        return 0.5 * ((p * np.abs(D)).sum() - abs((p * D).sum()))

    def gain_direct(sid_):
        ks = np.unique(sid_)
        best = sum((sid_ == k).mean() * min(LA[sid_ == k].mean(), LB[sid_ == k].mean()) for k in ks)
        return min(LA.mean(), LB.mean()) - best
    check("D1 closed form == direct", abs(gain_closed(sid) - gain_direct(sid)) < 1e-12,
          f"({gain_closed(sid):.5f})")
    sid2 = sid * 2 + rng.integers(0, 2, n)
    oracle = 0.5 * (np.abs(LA - LB).mean() - abs((LA - LB).mean()))
    check("D2 refinement monotone and below oracle", gain_closed(sid) <= gain_closed(sid2) + 1e-12 <= oracle + 2e-12,
          f"({gain_closed(sid):.5f} <= {gain_closed(sid2):.5f} <= {oracle:.5f})")

    # (2) D3 on random disk masks: pointwise bounds
    gt = _disk((32, 32), 10)
    viol_j = viol_d = 0
    dj_all, w_all = [], []
    for _ in range(400):
        a = _disk(rng.uniform(26, 38, 2), rng.uniform(7, 13))
        b = _disk(rng.uniform(26, 38, 2), rng.uniform(7, 13))
        dj = jaccard_distance(a, b)
        W_ = dice(b, gt) - dice(a, gt)           # = L_A - L_B
        viol_j += abs(jaccard_distance(a, gt) - jaccard_distance(b, gt)) > dj + 1e-9
        viol_d += abs(W_) > 2 * dj + 1e-6
        dj_all.append(dj); w_all.append(W_)
    check("D3 pointwise bounds (Jaccard and Dice)", viol_j == 0 and viol_d == 0, f"(violations {viol_j}, {viol_d})")
    w_all = np.array(w_all)
    check("D3 ceiling: oracle gain <= E d_J", 0.5 * (np.abs(w_all).mean() - abs(w_all.mean())) <= np.mean(dj_all))

    # (3) end-to-end on planted data
    d = _planted(n=1600)
    rows, s = analyse_two_models(d, bins=["f=0.5"], default="auto", alpha=0.1, bound="hoeffding", cv=5)
    tab = s["subsets"]
    check("planted D_k have opposite signs (~ -0.3, +0.3)", tab[0]["D_k"] < -0.2 and tab[1]["D_k"] > 0.2,
          f"({tab[0]['D_k']:.3f}, {tab[1]['D_k']:.3f})")
    check("exactly one subset switched, the right one",
          len(s["safe_assignment"]["switched_subsets"]) == 1 and sum(t["switch_to_alternative"] for t in tab) == 1)
    sw_k = [i for i, t in enumerate(tab) if t["switch_to_alternative"]][0]
    check("switched subset is where the alternative is better",
          (s["safe_assignment"]["alternative"] == "A") == (tab[sw_k]["D_k"] < 0))
    cf = s["cross_fitted"]
    check("cross-fitted safe rule beats best single by about half the gap", cf["gain_safe_vs_best_single"] > 0.1 and cf["gain_safe_ci95"][0] > 0.05,
          f"(gain {cf['gain_safe_vs_best_single']:.3f}, CI {cf['gain_safe_ci95'][0]:.3f}..{cf['gain_safe_ci95'][1]:.3f})")
    check("pooled ceiling and violations", s["pooled"]["ceiling_holds"] and s["pooled"]["violations_dice"] == 0 and s["pooled"]["violations_jaccard"] == 0)
    sc = s["split_certificate"]
    check("split certificate > 0", sc["certified"] and sc["G_lower_bound"] > 0, f"(G_hat {sc['G_hat']:.3f}, lb {sc['G_lower_bound']:.3f})")
    # provable range from a dJ bin: upper edge s -> c = min(1, 2 s)
    d_close = _planted(n=400, seed=3, good=(0.0, 1.5), bad=(0.0, 1.5))     # models that mostly agree
    rows_dj, s_dj = analyse_two_models(d_close, bins=["dJ=0.1"], cv=0, split_frac=0)
    cs = sorted(round(t["c_k"], 12) for t in s_dj["subsets"])
    check("range from dJ bin: c = 2*0.1 below the cut, 1 above", cs == [0.2, 1.0], f"(c_k = {cs})")
    k_lo = [i for i, t in enumerate(s_dj["subsets"]) if t["c_k"] < 1][0]
    in_lo = rows_dj["subset"] == k_lo
    check("cases in the low-dJ bin really have |W| <= c_k",
          in_lo.any() and np.abs(rows_dj["W_lossA_minus_lossB"][in_lo]).max() <= s_dj["subsets"][k_lo]["c_k"] + 1e-9,
          f"(n={int(in_lo.sum())}, max|W|={np.abs(rows_dj['W_lossA_minus_lossB'][in_lo]).max():.3f})")
    # empirical Bernstein also switches on the strong planted effect
    _, s_b = analyse_two_models(d, bins=["f=0.5"], bound="bernstein", cv=0, split_frac=0)
    check("empirical-Bernstein switches the planted subset", len(s_b["safe_assignment"]["switched_subsets"]) == 1)

    # (4) null: alternative nowhere better -> safe rule switches at most alpha of the time; plug-in rule often switches
    alpha, reps, K, nn = 0.1, 300, 4, 400
    cnt = {"hoeffding": 0, "bernstein": 0, "none": 0}
    for r in range(reps):
        sid_ = rng.integers(0, K, nn)
        u_ = np.clip(rng.normal(0, 0.05, nn), -1, 1)           # true gain 0 in every subset
        for bd in cnt:
            cnt[bd] += any(x["switch"] for x in assign_switches(u_, sid_, K, np.ones(K), alpha, bd, 20))
    check("null: safe rules switch <= alpha", cnt["hoeffding"] / reps <= alpha and cnt["bernstein"] / reps <= alpha,
          f"(hoeffding {cnt['hoeffding']/reps:.3f}, bernstein {cnt['bernstein']/reps:.3f})")
    check("null: plug-in rule switches often (winner's curse)", cnt["none"] / reps > 0.5, f"({cnt['none']/reps:.3f})")

    # (5) D6 soft fusion: identity and optimality
    pa_, pb_ = rng.uniform(size=(40, 8, 8)), rng.uniform(size=(40, 8, 8))
    y_ = (rng.uniform(size=(40, 8, 8)) > 0.5).astype(float)
    sb = soft_brier(pa_, pb_, y_, np.zeros(40, int), 1)[0]
    lam = sb["lambda_A"]
    ident = lam * sb["R_A"] + (1 - lam) * sb["R_B"] - lam * (1 - lam) * sb["ambiguity"]
    grid = [((l * pa_ + (1 - l) * pb_ - y_) ** 2).mean() for l in np.linspace(0, 1, 201)]
    check("D6 identity and optimal lambda", abs(ident - sb["R_soft"]) < 1e-12 and sb["R_soft"] <= min(grid) + 1e-9
          and sb["R_soft"] <= sb["R_hard_best"] + 1e-12)
    print("\nTWO-MODEL SELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# [註解] 命令列入口：讀 --npz → analyse → 寫出 per_case.csv、summary.json；--selftest 則執行自我測試。
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz")
    ap.add_argument("--out-dir", default="diag_out")
    ap.add_argument("--delta", type=float, default=0.5, help="Dice below this = true failure")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 5])
    ap.add_argument("--cand-thr", type=float, default=0.2, help="probability threshold for candidate regions")
    ap.add_argument("--score", default="max", choices=["max", "sum", "mean"], help="candidate ranking score")
    ap.add_argument("--hit-frac", type=float, default=0.3, help="fraction of GT area a candidate must cover to count as a hit")
    ap.add_argument("--tau", action="append", default=[], help="feature=threshold (repeatable)")
    ap.add_argument("--shape-features", nargs="*", default=None, help="names of features that are functions of the mask only")
    ap.add_argument("--gamma-over-delta", type=float, default=None, help="Gamma/Delta for the break-even precision test (Part A)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--two-model", action="store_true", help="two-model routing mode (Part D)")
    ap.add_argument("--bins", action="append", default=[], help="subset definition: name=cut1,cut2 or name=qN (repeatable; 'dJ' is built in)")
    ap.add_argument("--default", default="auto", choices=["auto", "A", "B"], help="default model (should be fixed independently of the sample)")
    ap.add_argument("--alpha", type=float, default=0.1, help="failure probability of the safe-switching guarantee")
    ap.add_argument("--bound", default="hoeffding", choices=["hoeffding", "bernstein", "none"])
    ap.add_argument("--range", type=float, default=1.0, dest="c_assume", help="ASSUMED bound c on |L_A - L_B| (default 1 is always valid)")
    ap.add_argument("--cv", type=int, default=5, help="folds for the cross-fitted estimate (0 = skip)")
    ap.add_argument("--min-n", type=int, default=20, help="subsets with fewer cases are never switched")
    ap.add_argument("--split-frac", type=float, default=0.5, help="selection fraction for the split certificate (0 = skip)")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest() or selftest_two_model())
    if not a.npz:
        ap.error("--npz is required (or use --selftest)")
    d = dict(np.load(a.npz, allow_pickle=True))
    if a.two_model:
        rows, summary = analyse_two_models(d, a.bins, a.default, a.alpha, a.bound, a.c_assume, a.cv,
                                           a.min_n, a.split_frac, a.seed)
        _write_outputs(rows, summary, a.out_dir)
        return
    taus = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.tau}
    rows, summary = analyse(d, a.delta, tuple(a.ks), a.cand_thr, a.score, a.hit_frac, taus,
                            a.shape_features, a.gamma_over_delta, a.seed)
    _write_outputs(rows, summary, a.out_dir)


if __name__ == "__main__":
    main()
