"""
jepa_expert_pipeline.py -- the six-step JEPA + synthetic-data + routed-expert pipeline (Part E).

    1. Pretrain a JEPA on unlabeled images (I-JEPA style: predict latent embeddings of masked blocks).
    2. Train the anchor segmentation model on the JEPA backbone.
    3. Flag out-of-fold (OOF) failures of the anchor on the training set.
    4. Synthesize failure-mimicking cases (lesion copy-paste); keep those on which the anchor fails and whose
       embedding is close to a real failure (and whose gradient is positively aligned with a validation failure).
    5. Fine-tune an expert on flagged failures (weight beta_flag) + synthetic cases + replay of normal cases.
    6. Route: a label-free flag (JEPA latent surprise and/or TTA disagreement) sends flagged cases to the expert;
       the threshold is chosen on D1 and the gain is certified ONCE on D2 (Prop. treecert / Cor. certfree).

STATUS: the PyTorch code in this file was written without a PyTorch installation available and has only been
syntax-checked.  The numpy parts (synthesis, selection, routing, certificate, JEPA block masks) are tested in
jepa_pipeline_utils.py.  Run --smoke first (tiny synthetic data, minutes on CPU) and fix any shape/dtype errors.

Data (npz):  train_x, train_y, val_x, val_y, test_x, test_y   float images in [0,1] (N,H,W), masks {0,1} (N,H,W),
             all resized to cfg.img;  optional unlab_x (unlabeled images for step 1).
Validation is split into D1 (selection: expert epoch, gradient filter, flag, tau) and D2 (certification and
kappa/W1 diagnostics only, never used for any choice).  Test images are never used in step 1 or in any choice.

Usage
    python jepa_expert_pipeline.py --smoke --out smoke_out
    python jepa_expert_pipeline.py --data busi.npz --out run1 --set img=256 patch=16 seg_epochs=60
    python jepa_expert_pipeline.py --data busi.npz --out run1_nojepa --no-jepa          # 2x2 ablation
    python jepa_expert_pipeline.py --data busi.npz --out run1_nosyn  --no-synthetic     # 2x2 ablation
    python failure_diagnostics.py --coverage --npz run1/coverage.npz --out-dir run1/cov  # kappa and W1
"""
# [註解] 整體：教授 routing_theory 第 E 部分的六步流程（JEPA 預訓練 → anchor → 找失敗 → 合成 → 專家 → 分流與認證）
# [註解] 我們的用法（BUSI）：python jepa_expert_pipeline.py --data busi.npz --out runs/full --set oof_epochs=60
# [註解]   另外三組消融：--no-jepa（不預訓練）、--no-synthetic（不合成）、兩者都不用
# [註解] H-SAM 的 JEPA loss（patch_hsam_jepa.py）只用了這個檔案的 Cfg、JEPA（載入第 1 步存的 jepa.pt）、Predictor，
# [註解]   以及 jepa_pipeline_utils.py 的 sample_block_masks
# [註解] 只改了一行：case_embeddings 的 return（標 [fix]，清單為空時不出錯）；其餘程式逐字相同，只加了 # [註解]
import argparse
import copy
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict, fields

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jepa_pipeline_utils as U  # noqa: E402


# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------
@dataclass
# [註解] 所有設定（--set key=value 可改）。影像 256×256、切成 16×16 格（每格 16 像素），ViT 192 維 6 層 3 頭；
# [註解] 預測器 96 維 3 層；第 1 步 100 epoch、EMA 0.996 → 1；第 2 步 60 epoch；第 3 步 5 折、每折 30 epoch（我們改 60）；
# [註解] 失敗 = Dice < 0.5；第 4 步每張失敗合成 20 張、最多留 5 張；第 5 步專家 15 epoch、失敗 ×3、L2-SP 0.1；
# [註解] 第 6 步旗標 = surprise 與 TTA 合併，門檻在 D1 上選、在 D2 上認證（信心 90%）
class Cfg:
    img: int = 256
    patch: int = 16              # power of two
    dim: int = 192
    depth: int = 6
    heads: int = 3
    pred_dim: int = 96
    pred_depth: int = 3
    bs: int = 8
    seed: int = 0
    # step 1
    use_jepa: bool = True
    jepa_epochs: int = 100
    jepa_lr: float = 5e-4
    ema_start: float = 0.996
    n_target: int = 4
    # step 2
    seg_epochs: int = 60
    lr: float = 3e-4
    # step 3
    oof_folds: int = 5
    oof_epochs: int = 30
    fail_dice: float = 0.5       # a case is a failure if Dice < fail_dice
    # step 4
    use_synthetic: bool = True
    syn_per_failure: int = 20
    syn_keep_per_failure: int = 5
    emb_quantile: float = 0.5
    syn_contrast_lo: float = 0.4
    syn_contrast_hi: float = 1.0
    # step 5
    expert_epochs: int = 15
    expert_lr: float = 1e-4
    beta_flag: float = 3.0
    beta_syn: float = 1.0
    replay_ratio: float = 1.0
    l2sp: float = 0.1
    # step 6
    flag: str = "combined"       # surprise | tta | combined
    grid_K: int = 20
    conf_delta: float = 0.1
    cert_frac: float = 0.5       # fraction of the validation set kept as D2
    pca_note: str = "kappa/W1 are computed by failure_diagnostics.py --coverage"


# ----------------------------------------------------------------------------
# models
# ----------------------------------------------------------------------------
# [註解] 小型 ViT 編碼器：16×16 卷積切格 → 加位置編碼 → 6 層 Transformer → LayerNorm，輸出每一格一個 192 維特徵
# [註解] keep = 只保留哪些格子（JEPA 的學生只看沒被遮住的格子）
class ViT(nn.Module):
    def __init__(self, img, patch, dim, depth, heads, in_ch=1):
        super().__init__()
        self.g = img // patch
        self.dim = dim
        self.patch = nn.Conv2d(in_ch, dim, patch, patch)
        self.pos = nn.Parameter(torch.zeros(1, self.g * self.g, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, keep=None):
        t = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        if keep is not None:
            t = t[:, keep]
        return self.norm(self.blocks(t))


# [註解] 預測器：輸入看得到的格子的特徵 + 被遮住格子的位置，輸出被遮住格子的特徵（猜答案）
# [註解] 被遮住的格子用一個可學的 mask_token 加上位置編碼代替
class Predictor(nn.Module):
    """Predicts target-token embeddings from context-token embeddings plus positional mask tokens."""

    def __init__(self, g, dim, pdim, depth, heads):
        super().__init__()
        self.inp = nn.Linear(dim, pdim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pdim))
        self.pos = nn.Parameter(torch.zeros(1, g * g, pdim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        h = max(1, min(heads, pdim // 16))
        while pdim % h:
            h -= 1
        layer = nn.TransformerEncoderLayer(pdim, h, 4 * pdim, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(pdim)
        self.out = nn.Linear(pdim, dim)

    def forward(self, ctx_tokens, ctx_idx, tgt_idx):
        B = ctx_tokens.shape[0]
        c = self.inp(ctx_tokens) + self.pos[:, ctx_idx]
        m = self.mask_token.expand(B, len(tgt_idx), -1) + self.pos[:, tgt_idx]
        z = self.blocks(torch.cat([c, m], 1))
        return self.out(self.norm(z[:, c.shape[1]:]))


# [註解] JEPA = 學生編碼器 enc + 老師編碼器 tgt（一開始是學生的複本，不做反向傳播）+ 預測器 pred
# [註解] H-SAM 的 jepaours 用的是這裡的 tgt（第 1 步訓練完、存在 jepa.pt）
class JEPA(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = cfg
        self.enc = ViT(cfg.img, cfg.patch, cfg.dim, cfg.depth, cfg.heads)
        self.tgt = copy.deepcopy(self.enc)
        for p in self.tgt.parameters():
            p.requires_grad = False
        self.pred = Predictor(self.enc.g, cfg.dim, cfg.pred_dim, cfg.pred_depth, cfg.heads)

    @torch.no_grad()
    # [註解] 老師 = m × 老師 + (1 − m) × 學生（慢慢跟上學生，避免所有輸出變成同一個值）
    def ema(self, m):
        for pt, pe in zip(self.tgt.parameters(), self.enc.parameters()):
            pt.mul_(m).add_(pe.detach(), alpha=1 - m)

    # [註解] JEPA loss：隨機遮 4 個區塊 → 學生只看剩下的格子 → 預測器猜 4 個區塊的特徵 → 和老師看完整影像的特徵比 SmoothL1，取平均
    def loss(self, x, rng):
        dev = x.device
        ctx, tgs = U.sample_block_masks(self.enc.g, rng, n_target=self.cfg.n_target)
        ctx_t = torch.as_tensor(ctx, device=dev)
        with torch.no_grad():
            h = F.layer_norm(self.tgt(x), (self.cfg.dim,))
        z = self.enc(x, keep=ctx_t)
        total = 0.0
        for t in tgs:
            tt = torch.as_tensor(t, device=dev)
            total = total + F.smooth_l1_loss(self.pred(z, ctx_t, tt), h[:, tt])
        return total / len(tgs)

    @torch.no_grad()
    # [註解] 「驚訝度」圖：把 16×16 格分成 4×4 = 16 個區塊，每次遮一塊讓預測器猜，猜錯越多 = 這塊越不像平常的組織
    # [註解] 第 6 步用來判斷 anchor 的預測可不可信（psi_surprise）
    def surprise_map(self, x):
        """Per-pixel latent prediction error: tile the token grid into blocks, predict each block's target
        embedding from the rest of the image, and record the squared error.  Returns (B,H,W)."""
        dev, B = x.device, x.shape[0]
        g = self.enc.g
        b = max(g // 4, 1)
        h = F.layer_norm(self.tgt(x), (self.cfg.dim,))
        flat = torch.zeros(B, g * g, device=dev)
        for by in range(0, g, b):
            for bx in range(0, g, b):
                blk = torch.zeros(g, g, dtype=torch.bool)
                blk[by:by + b, bx:bx + b] = True
                tt = blk.flatten().nonzero().squeeze(1).to(dev)
                cc = (~blk.flatten()).nonzero().squeeze(1).to(dev)
                p = self.pred(self.enc(x, keep=cc), cc, tt)
                flat[:, tt] = ((p - h[:, tt]) ** 2).mean(-1)
        e = flat.view(B, 1, g, g)
        return F.interpolate(e, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]


def _gn(c):
    return nn.GroupNorm(4, c)


# [註解] 分割模型（anchor 與專家共用）：ViT 編碼器（--no-jepa 以外，從 JEPA 的學生編碼器初始化）+ 反卷積 decoder 放大回 256 + 1×1 輸出層
class SegNet(nn.Module):
    """ViT encoder (optionally initialised from the JEPA context encoder) + conv-transpose decoder + 1x1 head."""

    def __init__(self, cfg: Cfg, enc=None):
        super().__init__()
        self.enc = copy.deepcopy(enc) if enc is not None else ViT(cfg.img, cfg.patch, cfg.dim, cfg.depth, cfg.heads)
        ups = int(round(math.log2(cfg.patch)))
        ch = [cfg.dim] + [max(4 * (cfg.dim // (2 ** (i + 1)) // 4), 16) for i in range(ups)]
        layers = []
        for i in range(ups):
            layers += [nn.ConvTranspose2d(ch[i], ch[i + 1], 2, 2), _gn(ch[i + 1]), nn.ReLU(True),
                       nn.Conv2d(ch[i + 1], ch[i + 1], 3, padding=1), _gn(ch[i + 1]), nn.ReLU(True)]
        self.dec = nn.Sequential(*layers)
        self.head = nn.Conv2d(ch[-1], 1, 1)

    def features(self, x):
        t = self.enc(x)
        B, N, D = t.shape
        g = self.enc.g
        return self.dec(t.transpose(1, 2).reshape(B, D, g, g))

    def forward(self, x):
        return self.head(self.features(x))


# ----------------------------------------------------------------------------
# training utilities
# ----------------------------------------------------------------------------
# [註解] 資料增強：隨機左右翻轉 + 旋轉 ±10° + 縮放 ±10% + 平移，影像和標註用同一個轉換
def aug_pair(x, y=None):
    """Random flip + small affine, applied identically to image and mask."""
    B, dev = x.shape[0], x.device
    flip = (torch.rand(B, device=dev) < 0.5)[:, None, None, None]
    x = torch.where(flip, x.flip(-1), x)
    if y is not None:
        y = torch.where(flip, y.flip(-1), y)
    ang = (torch.rand(B, device=dev) - 0.5) * 2 * math.radians(10)
    sc = 1 + (torch.rand(B, device=dev) - 0.5) * 0.2
    t = (torch.rand(B, 2, device=dev) - 0.5) * 0.1
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, t[:, 0]], 1), torch.stack([sin, cos, t[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    if y is not None:
        y = F.grid_sample(y, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    return x, y


# [註解] 逐張 loss = BCE + soft Dice（每張影像一個值，方便加權）
def seg_loss_per_sample(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none").mean((1, 2, 3))
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    den = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    return bce + 1 - (2 * inter + 1) / (den + 1)


def _tt(a, dev):
    return torch.from_numpy(np.ascontiguousarray(a)).float()[:, None].to(dev)


# [註解] 第 1 步：用沒有標註的影像訓練 JEPA（我們是 BUSI 訓練 413 + 驗證 104 = 517 張，不含測試集）
# [註解] 每個 batch：增強 → JEPA loss → 更新學生與預測器 → EMA 更新老師（m 從 0.996 線性升到 1）
def pretrain_jepa(jepa, X, cfg, dev):
    opt = torch.optim.AdamW(list(jepa.enc.parameters()) + list(jepa.pred.parameters()), lr=cfg.jepa_lr, weight_decay=0.04)
    N = len(X)
    T = max(cfg.jepa_epochs * math.ceil(N / cfg.bs), 1)
    rng = np.random.default_rng(cfg.seed)
    t = 0
    jepa.train()
    for ep in range(cfg.jepa_epochs):
        perm = rng.permutation(N)
        tot = 0.0
        for i in range(0, N, cfg.bs):
            idx = perm[i:i + cfg.bs]
            if len(idx) < 2 and N >= 2:
                continue
            x, _ = aug_pair(_tt(X[idx], dev))
            loss = jepa.loss(x, rng)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(jepa.parameters(), 1.0)
            opt.step()
            jepa.ema(cfg.ema_start + (1 - cfg.ema_start) * t / T)
            t += 1
            tot += float(loss)
        if ep % max(cfg.jepa_epochs // 10, 1) == 0:
            print(f"  [jepa] epoch {ep + 1}/{cfg.jepa_epochs} loss {tot / max(N // cfg.bs, 1):.4f}", flush=True)
    jepa.eval()


# [註解] 加權分割訓練：loss = Σ w_i L_i / Σ w_i（和我們的 Ψ 加權 ÷n 同一個概念），可加 L2-SP（不要離 anchor 太遠）
# [註解] 編碼器學習率 × 0.5；cosine 學習率；on_epoch 有給時，取驗證分數最好的 epoch（best）
def train_seg(model, X, Y, w, epochs, lr, dev, bs, aug=True, l2sp=0.0, ref=None, on_epoch=None, seed=0,
              wd=1e-4, enc_lr_mult=0.5):
    """Weighted segmentation training.  Loss = sum_i w_i L_i / sum_i w_i (+ L2-SP towards ref).
    on_epoch(model, ep) -> score; if given, the best-scoring epoch's weights are restored."""
    rng = np.random.default_rng(seed)
    N = len(X)
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": lr * enc_lr_mult},
                             {"params": list(model.dec.parameters()) + list(model.head.parameters()), "lr": lr}],
                            weight_decay=wd)
    steps = max(epochs * math.ceil(N / bs), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    best = None
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(N)
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2 and N >= 2:
                continue
            x, y = _tt(X[idx], dev), _tt(Y[idx], dev)
            if aug:
                x, y = aug_pair(x, y)
            li = seg_loss_per_sample(model(x), y)
            wi = torch.from_numpy(np.asarray(w[idx], np.float32)).to(dev)
            loss = (wi * li).sum() / wi.sum()
            if l2sp > 0 and ref is not None:
                loss = loss + l2sp * sum(((p - ref[n]) ** 2).sum() for n, p in model.named_parameters())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if on_epoch is not None:
            sc = on_epoch(model, ep)
            if best is None or sc > best[0]:
                best = (sc, copy.deepcopy(model.state_dict()), ep)
    if best is not None:
        model.load_state_dict(best[1])
        return best[2]
    return epochs - 1


@torch.no_grad()
# [註解] 預測：輸出每個像素是腫瘤的機率（sigmoid）
def predict_probs(model, X, dev, bs=16):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.sigmoid(model(_tt(X[i:i + bs], dev)))[:, 0].cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0,) + X.shape[1:], np.float32)


@torch.no_grad()
# [註解] TTA 不一致度：原圖、左右翻、上下翻、gamma 0.8、gamma 1.25 五種看法的預測，兩兩 (1 − Dice) 的平均
# [註解] 越大 = 模型越不確定（不看標註，可當失敗旗標）
def tta_disagreement(model, X, dev, bs=8):
    """Mean pairwise (1-Dice) between predictions under 5 views (id, h-flip, v-flip, gamma 0.8, gamma 1.25)."""
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        x = _tt(X[i:i + bs], dev)
        views = [(x, lambda p: p), (x.flip(-1), lambda p: p.flip(-1)), (x.flip(-2), lambda p: p.flip(-2)),
                 (x.clamp(0, 1) ** 0.8, lambda p: p), (x.clamp(0, 1) ** 1.25, lambda p: p)]
        ms = [(inv(torch.sigmoid(model(v)))[:, 0] > 0.5).cpu().numpy() for v, inv in views]
        for b in range(x.shape[0]):
            out.append(U.pairwise_disagreement([m[b] for m in ms]))
    return np.array(out)


@torch.no_grad()
# [註解] 每張影像的特徵向量 = [腫瘤區域格子的平均特徵, 全部格子的平均特徵]（各自正規化），用老師編碼器算
# [註解] 第 4 步用來判斷合成影像「像不像」真正的失敗影像
def case_embeddings(enc, X, M, dev, bs=16):
    """Embedding of a case = [L2-normalised mean of the lesion tokens, L2-normalised mean of all tokens]
    from the (target / frozen) encoder.  M is the lesion mask used to pick the tokens."""
    enc.eval()
    out = []
    for i in range(0, len(X), bs):
        x = _tt(X[i:i + bs], dev)
        m = _tt(M[i:i + bs], dev)
        t = enc(x)
        g = enc.g
        sel = (F.adaptive_avg_pool2d(m, g) > 0.25).flatten(1).float()
        glob = F.normalize(t.mean(1), dim=-1)
        les = (t * sel[..., None]).sum(1) / sel.sum(1, keepdim=True).clamp(min=1)
        les = torch.where(sel.sum(1, keepdim=True) > 0, les, t.mean(1))
        out.append(torch.cat([F.normalize(les, dim=-1), glob], -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2 * enc.dim), np.float32)   # [fix] empty input (e.g. no normal cases)


# [註解] 每張影像對輸出層（1×1 head）的梯度（同 failure_diagnostics 的梯度對齊，用最後一層的版本）
def last_layer_grads(model, X, Y, dev, bs=8):
    """Per-case gradient of the segmentation loss w.r.t. the 1x1 head (weights+bias), at the model's weights.
    This is the g of Parts C and E (last-layer version).  Returns (N,P)."""
    model.eval()
    params = list(model.head.parameters())
    G = []
    for i in range(0, len(X), bs):
        x, y = _tt(X[i:i + bs], dev), _tt(Y[i:i + bs], dev)
        with torch.no_grad():
            f = model.features(x)
        for b in range(x.shape[0]):
            loss = seg_loss_per_sample(model.head(f[b:b + 1]), y[b:b + 1]).sum()
            gr = torch.autograd.grad(loss, params)
            G.append(torch.cat([g.flatten() for g in gr]).detach().cpu().numpy())
    return np.stack(G) if G else np.zeros((0, 1))


# ----------------------------------------------------------------------------
# pipeline pieces
# ----------------------------------------------------------------------------
# [註解] 第 3 步：5 折交叉，每折重新訓練一個 anchor，預測沒看過的那一折 → 每張訓練影像都有「沒看過時」的 Dice
# [註解] Dice < 0.5 = 訓練集的失敗影像（類似我們用 Ψ 挑加權清單，但這裡用標註）
def oof_failures(cfg, X, Y, enc_init, dev):
    """Step 3: k-fold out-of-fold Dice of freshly trained anchors (a failure is a case the model did not see)."""
    d = np.zeros(len(X))
    for k, (tr, va) in enumerate(U.kfold_indices(len(X), cfg.oof_folds, cfg.seed)):
        m = SegNet(cfg, enc_init).to(dev)
        train_seg(m, X[tr], Y[tr], np.ones(len(tr)), cfg.oof_epochs, cfg.lr, dev, cfg.bs, seed=cfg.seed + k)
        d[va] = U.dice_batch(predict_probs(m, X[va], dev) > 0.5, Y[va] > 0)
        print(f"  [oof] fold {k + 1}/{cfg.oof_folds}: mean Dice {d[va].mean():.3f}", flush=True)
    return d


def _centroid(mask):
    ys, xs = np.nonzero(mask)
    return (float(ys.mean()), float(xs.mean())) if len(ys) else None


# [註解] 第 4 步（產生候選）：每張失敗影像當背景，隨機拿另一張訓練影像的腫瘤貼上去（縮放、旋轉、降低對比），各做 20 次
def synthesize_for_failures(cfg, Xtr, Ytr, fail_idx, rng):
    cx, cy, src, infos = [], [], [], []
    for f in fail_idx:
        for _ in range(cfg.syn_per_failure):
            j = int(rng.integers(len(Xtr)))
            if j == f:
                continue
            ctr = _centroid(Ytr[f]) if rng.random() < 0.5 else None
            r = U.synthesize_case(Xtr[f], Ytr[f], Xtr[j], Ytr[j], rng, center=ctr,
                                  contrast=(cfg.syn_contrast_lo, cfg.syn_contrast_hi))
            if r is None:
                continue
            cx.append(r[0])
            cy.append(r[1].astype(np.float32))
            src.append(int(f))
            infos.append(r[2])
    if not cx:
        return np.zeros((0,) + Xtr.shape[1:], np.float32), np.zeros((0,) + Xtr.shape[1:], np.float32), np.zeros(0, int), []
    return np.stack(cx).astype(np.float32), np.stack(cy), np.array(src), infos


# [註解] 把分數換成百分位（用 D1 的分布），讓 surprise 和 TTA 兩種分數可以平均
def make_cdf(ref):
    ref = np.sort(np.asarray(ref, float))
    return lambda v: np.searchsorted(ref, np.asarray(v, float), side="right") / max(len(ref), 1)


# [註解] 主流程：讀資料 → 六步 → 存 report.json
def run(cfg: Cfg, data: dict, out_dir: str, dev: str = "cpu"):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    f32 = lambda a: np.asarray(a, np.float32)  # noqa: E731
    Xtr, Ytr = f32(data["train_x"]), f32(data["train_y"])
    Xv, Yv = f32(data["val_x"]), f32(data["val_y"])
    Xte, Yte = f32(data["test_x"]), f32(data["test_y"])
    rep = {"cfg": asdict(cfg), "n_train": len(Xtr), "n_val": len(Xv), "n_test": len(Xte)}

    # [註解] 驗證集分兩半：D1 用來做所有選擇（專家 epoch、合成的梯度篩選、門檻），D2 只用來認證，不參與任何選擇
    # D1 / D2 split of the validation set
    perm = rng.permutation(len(Xv))
    n2 = int(round(cfg.cert_frac * len(Xv)))
    i2, i1 = np.sort(perm[:n2]), np.sort(perm[n2:])
    rep["n_D1"], rep["n_D2"] = len(i1), len(i2)

    # [註解] 第 1 步：JEPA 預訓練，存 jepa.pt（H-SAM 的 jepaours 用的就是這個檔案）
    # step 1: JEPA
    jepa = None
    if cfg.use_jepa:
        print("[1] JEPA pretraining (no labels)")
        jepa = JEPA(cfg).to(dev)
        unl = [Xtr, Xv] + ([f32(data["unlab_x"])] if "unlab_x" in data else [])
        pretrain_jepa(jepa, np.concatenate(unl), cfg, dev)
        torch.save(jepa.state_dict(), os.path.join(out_dir, "jepa.pt"))
    enc_init = jepa.enc if jepa is not None else None

    # [註解] 第 2 步：anchor = 一般的分割模型（全部權重 1），編碼器從 JEPA 初始化
    # step 2: anchor
    print("[2] anchor on the JEPA backbone" if cfg.use_jepa else "[2] anchor (random init, no JEPA)")
    anchor = SegNet(cfg, enc_init).to(dev)
    train_seg(anchor, Xtr, Ytr, np.ones(len(Xtr)), cfg.seg_epochs, cfg.lr, dev, cfg.bs, seed=cfg.seed)
    torch.save(anchor.state_dict(), os.path.join(out_dir, "anchor.pt"))
    emb_enc = jepa.tgt if jepa is not None else anchor.enc

    Pv = predict_probs(anchor, Xv, dev)
    dv = U.dice_batch(Pv > 0.5, Yv > 0)
    Pte = predict_probs(anchor, Xte, dev)
    dte = U.dice_batch(Pte > 0.5, Yte > 0)
    rep["anchor"] = {"val_dice": float(dv.mean()), "test_dice": float(dte.mean()),
                     "val_failures_D1": int((dv[i1] < cfg.fail_dice).sum()),
                     "val_failures_D2": int((dv[i2] < cfg.fail_dice).sum()),
                     "test_failures": int((dte < cfg.fail_dice).sum())}
    print(f"    anchor Dice  val {dv.mean():.3f}  test {dte.mean():.3f}")

    # [註解] 第 3 步：找出訓練集的失敗影像（見 oof_failures）
    # step 3: OOF failures
    print("[3] out-of-fold failures")
    d_oof = oof_failures(cfg, Xtr, Ytr, enc_init, dev)
    fail_idx = np.flatnonzero(d_oof < cfg.fail_dice)
    rep["oof"] = {"mean_dice": float(d_oof.mean()), "n_failures": int(len(fail_idx))}
    np.savez(os.path.join(out_dir, "oof.npz"), dice=d_oof, fail_idx=fail_idx)
    print(f"    {len(fail_idx)} OOF failures of {len(Xtr)}")
    if len(fail_idx) == 0:
        rep["note"] = "no OOF failures at this threshold; nothing to route"
        json.dump(rep, open(os.path.join(out_dir, "report.json"), "w"), indent=2)
        return rep

    # [註解] 第 4 步：合成後只留三個條件都成立的：anchor 在它上面失敗、特徵向量接近真正的失敗影像、
    # [註解] 梯度和 D1 的失敗影像方向一致（cos > 0）；每張失敗影像最多留 5 張
    # step 4: synthesis and selection
    Xs = np.zeros((0,) + Xtr.shape[1:], np.float32)
    Ys = Xs.copy()
    src_kept = np.zeros(0, int)
    E_syn_kept = np.zeros((0, 2 * cfg.dim))
    E_fail = case_embeddings(emb_enc, Xtr[fail_idx], Ytr[fail_idx], dev)
    if cfg.use_synthetic:
        print("[4] synthesizing failure-mimicking cases")
        cX, cY, csrc, _ = synthesize_for_failures(cfg, Xtr, Ytr, fail_idx, rng)
        rep["synthetic_candidates"] = int(len(cX))
        if len(cX):
            d_syn = U.dice_batch(predict_probs(anchor, cX, dev) > 0.5, cY > 0)
            E_syn = case_embeddings(emb_enc, cX, cY, dev)
            fail_d1 = i1[dv[i1] < cfg.fail_dice]
            grad_score = None
            if len(fail_d1):
                g_ref = last_layer_grads(anchor, Xv[fail_d1], Yv[fail_d1], dev)
                g_syn = last_layer_grads(anchor, cX, cY, dev)
                nr = np.linalg.norm(g_ref, axis=1, keepdims=True) + 1e-12
                ns = np.linalg.norm(g_syn, axis=1, keepdims=True) + 1e-12
                grad_score = ((g_syn / ns) @ (g_ref / nr).T).max(1)        # max cosine with a D1 failure
            keep, dist, thr = U.select_synthetic(E_syn, d_syn, E_fail, cfg.fail_dice, cfg.emb_quantile, None, grad_score)
            # cap per source failure: closest first
            capped = np.zeros_like(keep)
            for f in np.unique(csrc):
                ids = np.flatnonzero(keep & (csrc == f))
                capped[ids[np.argsort(dist[ids])[:cfg.syn_keep_per_failure]]] = True
            keep = capped
            Xs, Ys, src_kept = cX[keep], cY[keep], csrc[keep]
            E_syn_kept = E_syn[keep]
            rep["synthetic"] = {"candidates": int(len(cX)), "anchor_fails_on": int((d_syn < cfg.fail_dice).sum()),
                                "emb_threshold": float(thr), "kept": int(keep.sum()),
                                "grad_filter_used": grad_score is not None}
            np.savez(os.path.join(out_dir, "synthetic.npz"), x=Xs, y=Ys, src=src_kept, dist=dist[keep])
            print(f"    candidates {len(cX)} -> anchor fails {int((d_syn < cfg.fail_dice).sum())} -> kept {int(keep.sum())}")
    else:
        print("[4] skipped (--no-synthetic)")

    # [註解] 第 5 步：專家 = 從 anchor 繼續訓練，資料 = 失敗影像（×3）+ 合成影像（×1）+ 同樣數量的正常影像（×1，避免忘記）
    # [註解] 用 L2-SP 拉住不要離 anchor 太遠；選 D1 失敗影像上分數最好的 epoch
    # step 5: expert
    print("[5] expert: flagged failures + synthetic + replay")
    normal = np.setdiff1d(np.arange(len(Xtr)), fail_idx)
    n_rep = min(int(cfg.replay_ratio * (len(fail_idx) + len(Xs))), len(normal))
    rep_idx = rng.choice(normal, n_rep, replace=False) if n_rep > 0 else np.zeros(0, int)
    XU = np.concatenate([Xtr[fail_idx], Xs, Xtr[rep_idx]]).astype(np.float32)
    YU = np.concatenate([Ytr[fail_idx], Ys, Ytr[rep_idx]]).astype(np.float32)
    wU = np.concatenate([np.full(len(fail_idx), cfg.beta_flag), np.full(len(Xs), cfg.beta_syn),
                         np.ones(len(rep_idx))]).astype(np.float32)
    expert = copy.deepcopy(anchor)
    ref = {n: p.detach().clone() for n, p in anchor.named_parameters()}
    fail_d1 = i1[dv[i1] < cfg.fail_dice]
    sel_idx = fail_d1 if len(fail_d1) else i1

    def on_epoch(m, ep):
        return float(U.dice_batch(predict_probs(m, Xv[sel_idx], dev) > 0.5, Yv[sel_idx] > 0).mean())

    best_ep = train_seg(expert, XU, YU, wU, cfg.expert_epochs, cfg.expert_lr, dev, cfg.bs, l2sp=cfg.l2sp, ref=ref,
                        on_epoch=on_epoch, seed=cfg.seed + 99)
    torch.save(expert.state_dict(), os.path.join(out_dir, "expert.pt"))
    rep["expert"] = {"train_set": {"flagged": int(len(fail_idx)), "synthetic": int(len(Xs)), "replay": int(len(rep_idx))},
                     "best_epoch": int(best_ep), "selection_cases_D1": int(len(sel_idx))}

    # [註解] 第 6 步：分流。旗標分數高（看起來會失敗）的影像交給專家，其他給 anchor
    # [註解] 門檻 τ：在 D1 上選讓「交給專家的增益」最大的；再在 D2 上算一次 Hoeffding 下界，下界 > 0 才算「認證通過」
    # step 6: route + certify
    print("[6] routing flag, threshold on D1, certificate on D2")

    def scores(X):
        P = predict_probs(anchor, X, dev)
        out = {"probs": P, "tta": tta_disagreement(anchor, X, dev)}
        if jepa is not None:
            S = np.concatenate([jepa.surprise_map(_tt(X[i:i + 8], dev)).cpu().numpy() for i in range(0, len(X), 8)])
            out["surprise"] = np.array([U.psi_surprise(s, p > 0.5) for s, p in zip(S, P)])
        return out

    sc1, sc2, sct = scores(Xv[i1]), scores(Xv[i2]), scores(Xte)
    names = [n for n in ("surprise", "tta") if n in sc1]
    cdf = {n: make_cdf(sc1[n]) for n in names}            # CDFs fitted on D1 only

    def final_score(sc, mode):
        if mode == "combined":
            return np.mean([cdf[n](sc[n]) for n in names], axis=0)
        return np.asarray(sc[mode], float)

    mode = cfg.flag if (cfg.flag == "combined" or cfg.flag in names) else names[-1]
    if mode == "combined" and len(names) == 1:
        mode = names[0]
    rep["flag_used"] = mode
    fail1, fail2 = dv[i1] < cfg.fail_dice, dv[i2] < cfg.fail_dice
    rep["flag_auroc"] = {m: {"D1": U.auroc(final_score(sc1, m), fail1), "D2": U.auroc(final_score(sc2, m), fail2)}
                         for m in names + (["combined"] if len(names) > 1 else [])}

    Pe_v = predict_probs(expert, Xv, dev)
    Pe_te = predict_probs(expert, Xte, dev)
    L0 = 1 - dv
    Lt = 1 - U.dice_batch(Pe_v > 0.5, Yv > 0)
    sel = dict(score=final_score(sc1, mode), L0=L0[i1], Lt=Lt[i1])
    cert = dict(score=final_score(sc2, mode), L0=L0[i2], Lt=Lt[i2])
    rep["routing"] = U.route_and_certify(sel, cert, cfg.grid_K, cfg.conf_delta)
    tau = rep["routing"]["tau"]
    flag_te = final_score(sct, mode) >= tau
    P_route = np.where(flag_te[:, None, None], Pe_te, Pte)
    d_exp = U.dice_batch(Pe_te > 0.5, Yte > 0)
    d_route = U.dice_batch(P_route > 0.5, Yte > 0)
    hard = dte < cfg.fail_dice
    rep["test"] = {"anchor": float(dte.mean()), "expert_everywhere": float(d_exp.mean()), "routed": float(d_route.mean()),
                   "flagged_fraction": float(flag_te.mean()),
                   "anchor_on_anchor_failures": float(dte[hard].mean()) if hard.any() else None,
                   "routed_on_anchor_failures": float(d_route[hard].mean()) if hard.any() else None,
                   "n_anchor_failures": int(hard.sum())}
    print(json.dumps(rep["test"], indent=2))
    print("    certificate:", json.dumps({k: rep["routing"][k] for k in ("gain_hat", "margin", "lower_bound", "certified")}))

    # [註解] 輸出 coverage.npz 給 failure_diagnostics.py --coverage：算 κ（梯度覆蓋）與 W1（合成影像和真正失敗影像的特徵距離）
    # export for failure_diagnostics.py --coverage (D2 failures only: independent of J, the weights and the expert)
    f2 = i2[fail2]
    if len(f2):
        gU = last_layer_grads(anchor, XU, YU, dev)
        gF = last_layer_grads(anchor, Xv[f2], Yv[f2], dev)
        ref_idx = rng.choice(normal, min(100, len(normal)), replace=False)
        np.savez(os.path.join(out_dir, "coverage.npz"), grads_fail=gF, grads_syn=gU, weights_syn=wU,
                 emb_fail=case_embeddings(emb_enc, Xv[f2], Yv[f2], dev),
                 emb_syn=E_syn_kept if len(E_syn_kept) else case_embeddings(emb_enc, Xtr[fail_idx], Ytr[fail_idx], dev),
                 emb_ref=case_embeddings(emb_enc, Xtr[ref_idx], Ytr[ref_idx], dev))
        rep["coverage_export"] = {"n_D2_failures": int(len(f2)), "n_training_cases": int(len(XU))}
        if not len(E_syn_kept):
            rep["coverage_export"]["note"] = "no synthetic cases: emb_syn is the real training failures (W1 not informative)"
    rep["seconds"] = round(time.time() - t0, 1)
    json.dump(rep, open(os.path.join(out_dir, "report.json"), "w"), indent=2, default=float)
    print(f"done in {rep['seconds']}s -> {out_dir}/report.json")
    return rep


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def _apply_sets(cfg, sets):
    types = {f.name: f.type for f in fields(Cfg)}
    for kv in sets or []:
        k, v = kv.split("=", 1)
        if k not in types:
            raise SystemExit(f"unknown cfg key {k}")
        t = types[k]
        setattr(cfg, k, (v.lower() in ("1", "true", "yes")) if t in (bool, "bool") else
                (int(v) if t in (int, "int") else float(v) if t in (float, "float") else v))


# [註解] 命令列：--data 資料、--out 輸出資料夾、--no-jepa、--no-synthetic、--set 改設定、--smoke 用小型假資料測試
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data")
    ap.add_argument("--out", default="jepa_run")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true", help="tiny synthetic ultrasound-like data and a tiny model")
    ap.add_argument("--no-jepa", action="store_true", help="random-init encoder; anchor encoder is used for embeddings")
    ap.add_argument("--no-synthetic", action="store_true", help="skip step 4")
    ap.add_argument("--set", nargs="*", default=[], help="cfg overrides, e.g. img=256 seg_epochs=40")
    a = ap.parse_args()
    cfg = Cfg()
    if a.smoke:
        cfg = Cfg(img=64, patch=8, dim=64, depth=2, heads=2, pred_dim=32, pred_depth=1, bs=8, jepa_epochs=3, seg_epochs=6,
                  oof_folds=2, oof_epochs=3, syn_per_failure=4, syn_keep_per_failure=2, expert_epochs=3, fail_dice=0.6)
        X, Y, _ = U.make_smoke_data(90, 64, seed=0)
        data = dict(train_x=X[:50], train_y=Y[:50], val_x=X[50:74], val_y=Y[50:74], test_x=X[74:], test_y=Y[74:])
    else:
        if not a.data:
            ap.error("--data is required (or use --smoke)")
        data = dict(np.load(a.data))
    _apply_sets(cfg, a.set)
    if a.no_jepa:
        cfg.use_jepa = False
        if cfg.flag == "combined":
            cfg.flag = "tta"
    if a.no_synthetic:
        cfg.use_synthetic = False
    run(cfg, data, a.out, a.device)


if __name__ == "__main__":
    main()
