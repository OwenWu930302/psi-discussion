# BUSI：困難樣本與過擬合（討論用實驗）

**結論**
1. U-KAN 在 BUSI 上有過擬合：訓練時加入隨機平移，測試集 Dice 0.782 → 0.818（+0.036，p < 0.001），重訓一次結果相同。
2. 測試集中 Dice 接近 0 的 9 張困難影像，任何資料增強都只到 0.06–0.09：這是「沒見過的類型」，正則化救不回來。
3. 搬進訓練集後這 9 張能到 0.962，但只是死記：平移 12 px 就掉到 0.188。
4. 通用正則化都沒有顯著效果：Dropout 10% / 30%、斑點雜訊相對 base3 分別 +0.002、+0.005、+0.004；Dropout 30% 重訓一次後 0.796 → 0.780，原本的小幅改善沒有重現。
5. Ψ8 加權在平移增強之上沒有額外效果（−0.008，p = 0.29）。
6. 那 9 張大多各自獨立：把其中 6 張搬進訓練集，留下的 3 張多半仍是 0，9 張中只有 2 張（`benign (223)` 0.76、`benign (257)` 0.92）被同類影像帶起來（第 9 節）。
7. 梯度對齊：Ψ8 加權清單的梯度和測試失敗影像的方向相反（17 維 rho_G −0.40、4,721 維 −0.37），隨機一般訓練影像也是負的（−0.18、−0.29），所以加權救不了這些影像（第 8.3 節）。
8. 推論時換模型：只看 H-SAM 的 Ψ8，超過門檻（訓練集第 50–90 百分位）就改用 U-KAN，每個門檻都比只用 H-SAM 差（−0.019 到 −0.036，p < 0.05）；換錯的約為換對的 2 倍（第 10 節；所有模型的比較長條圖在第 10.1 節）。
9. 異質化（教授 failure_diagnostics.py 新增的兩模型模式）：U-KAN 22 個 × H-SAM 11 個共 242 對，**沒有一對通過安全規則或分割驗證**；不加安全門檻時，只有配上較弱的星形先驗 H-SAM 才有進步，換完最高 0.836，仍低於單用最好的 H-SAM（psi8w3n_tc1 0.839）（第 11 節）。
10. 教授的 JEPA 六步流程（JEPA 預訓練 → anchor → 找失敗 → 合成 → 專家 → 分流與認證）：小型 ViT 自己做分割的 anchor 只有 0.52–0.65，JEPA 預訓練反而變差（0.524 對 0.654），專家都比 anchor 差，**4 組都沒有通過認證**；驗證集的認證半邊只有 52 張，Hoeffding 下界本身就要扣 0.30，增益不可能被證明（第 12 節）。
11. **多個 H-SAM 合用**（第 13 節）：10 個 Ψ8 加權模型逐像素投票 0.8434 最高（比 H-SAM 對照組 +0.0154，p = 0.09）；一般影像用對照組、Ψ8 超過門檻才交給 Ψ8 加權 + 旋轉一致性的專家 0.8397（+0.0116，p = 0.03，未做多重比較校正），但只比單用該專家多 0.0009；依 Ψ1、Ψ6、Ψ8 做成樹狀、或逐張挑「最穩定」的專家都沒有更好。
12. **症狀樹**（第 14 節）：Ψ8 超過門檻的影像，再依對照組畫出來的樣子（太小、好幾塊、輪廓凹凸）交給不同的「Ψ8 加權 + 特徵 loss」專家；門檻與專家都由訓練集決定，**0.8280 → 0.8444（+0.0164，p = 0.03），困難 14 張救回 5 張**，對照組 Dice 為 0 的 `malignant (105)`、`benign (223)` 變成 0.72、0.65。進步集中在少數影像，要在其他資料集驗證。

模型、切分、400 epoch、超參數、評估方式全部與 [U-KAN 官方](https://github.com/CUHK-AIM-Group/U-KAN) 相同，分析一律用最後一個 epoch（last）。
對照組 base2、base3、moved、Ψ 專家的逐張結果在 [psi-weighted-ukan/results/percase](https://github.com/OwenWu930302/psi-weighted-ukan/tree/main/results/percase)。
SAM 類模型（H-SAM，CVPR 2024）的 Ψ 加權結果在 [psi-weighted-hsam](https://github.com/OwenWu930302/psi-weighted-hsam)。

## 0. 模型一覽（依類別）

表中的 drop10 / drop30 在訓練資料夾與逐張檔名中是 drop1 / drop3（[aug_BUSI_models.csv](results/analysis/aug_BUSI_models.csv) 的 `train_name` 欄）。

| 類別 | 模型 | 做了什麼 / 回答的問題 | 訓練張數 |
|---|---|---|---|
| 對照組 | `base2` | 原版 U-KAN | 517 |
| 對照組 | `base3` | 原版重訓一次，量雜訊 | 517 |
| 搬移（動機） | `moved` | 9 張搬進訓練集：看過就會嗎？ | 526 |
| 搬移（動機） | `shift_moved` | 9 張搬進訓練集 + 平移增強：還能死記嗎？ | 526 |
| 搬移（動機） | `moved_g1`、`moved_g2`、`moved_g3` | 9 張中 6 張搬進訓練集，留 3 張測試：困難樣本是同一類嗎？（第 9 節） | 523 |
| 資料增強 | `shift` | 隨機平移 ±32 px | 517 |
| 資料增強 | `shift_r2` | shift 重訓一次，確認重現 | 517 |
| 資料增強 | `ssr` | 平移 + 縮放 ±10% + 旋轉 ±15° | 517 |
| 資料增強 | `ssr_int` | ssr + 亮度、對比、gamma | 517 |
| 通用正則化（Dropout、雜訊） | `drop10` | Dropout 10% | 517 |
| 通用正則化（Dropout、雜訊） | `drop30` | Dropout 30% | 517 |
| 通用正則化（Dropout、雜訊） | `drop30_r2` | drop30 重訓一次，確認重現 | 517 |
| 通用正則化（Dropout、雜訊） | `speckle` | 斑點雜訊：每個像素 ×[0.9, 1.1] | 517 |
| 平移增強 + Dropout | `shift_drop10` | 平移增強 + Dropout 10% | 517 |
| 平移增強 + Dropout | `shift_drop30` | 平移增強 + Dropout 30% | 517 |
| Ψ 加權 | `psi8w3n` | Ψ8 加權 ×3（原研究方法） | 517 |
| Ψ 加權 | `psi8w3n_shift` | 平移增強 + Ψ8 加權 | 517 |

## 資料夾

| 路徑 | 內容 |
|---|---|
| [code/](code/) | 對 `train.py` 的修改（patch_*.py）、訓練腳本（run_*.sh）、擾動測試（perturb_busi.py）、分析（make_busi_results.py） |
| [results/percase/](results/percase/) | 本倉庫每個模型的逐張 Dice（best、last），格式同 psi-weighted-ukan |
| [results/training_logs/](results/training_logs/) | 每個模型 400 epoch 的訓練紀錄 |
| [results/analysis/](results/analysis/) | 所有彙整表（下面每一節都註明用哪一個） |
| [results/diagnostics/](results/diagnostics/) | failure_diagnostics.py 的結果：每個模型一個資料夾，per_case.csv（每張一列）與 summary.json |
| [results/examples/](results/examples/) | 預測圖（綠 = 標註、紅 = 預測、黃字 = Dice）：perturb/、sweep/ = 那 9 張的擾動與平移；low_other/ = 第 7.1 節的 6 張；benign_116/ = 原圖、標註、base2 輸出 |
| [results/group_lists/](results/group_lists/) | 第 9 節每個分組模型搬進訓練集的 6 張 |
| [results/jepa/](results/jepa/) | 第 12 節：`jepa_BUSI.csv`（4 組彙整）、`<組>_report.json`（教授程式的輸出）、`<組>_coverage.json`（κ、W1） |
| [results/gating/](results/gating/) | 第 10 節：只看 H-SAM 的 Ψ8 門檻換模型（`gate_simple_BUSI_*`）；第 11 節：教授的兩模型檢查（`pairs_routing_BUSI.csv` = 242 對、`pairs_hsam_BUSI.csv` = H-SAM 兩兩 210 對、`two_model_base2_ctrl/` = 對照組一對的完整輸出）；第 13 節：門檻、樹狀、投票（`tree_vote_BUSI*`）、逐張選專家（`stable_expert_BUSI*`）、不看標註抓失敗（`disagree_auroc_BUSI*`）；第 14 節：症狀樹（`tree_loss_BUSI*`） |

## 1. 我們改了什麼：訓練時即時的資料增強，沒有增加樣本

訓練集 517 張、測試集 130 張都沒變。每次讀取一張訓練影像時隨機變換（影像與遮罩同步），同一張影像每個 epoch 看到的版本都不同；測試時不做任何變換。
唯一動到樣本的是 `moved`、`shift_moved`：把那 9 張測試影像搬進訓練集（訓練 526、測試 121）。

| `train.py` 選項 | 作用 | 程式 |
|---|---|---|
| （官方） | 隨機旋轉 90° + 翻轉 | 原版 |
| `--shift_aug 0.125` | 隨機平移 ±32 px（p = 0.5，邊緣補 0） | [patch_shiftaug.py](code/patch_shiftaug.py) |
| `--scale_aug 0.1 --rotate_aug 15` | 再加縮放 ±10%、旋轉 ±15° | [patch_aug2.py](code/patch_aug2.py) |
| `--intensity_aug 0.2` | 再加亮度、對比 ±20%、gamma 80–120 | [patch_aug2.py](code/patch_aug2.py) |
| `--noise_aug 0.1` | 斑點雜訊：每個像素 ×[0.9, 1.1]（p = 0.5，只改影像） | [patch_noise.py](code/patch_noise.py) |
| `--drop_rate 0.1` / `0.3` | KAN 層 Dropout（原版建立了但 forward 沒有呼叫，接上） | [patch_dropout.py](code/patch_dropout.py) |

不給任何選項時，資料增強與網路輸出和原版逐位元相同（已驗證）。訓練指令 = 官方指令 + 選項：

```
python train.py --arch UKAN --dataset busi --input_w 256 --input_h 256 --name busi_UKAN_shift --data_dir ./inputs --shift_aug 0.125
```

## 2. 每個模型的分數 — [aug_BUSI_models.csv](results/analysis/aug_BUSI_models.csv)

| 類別 | 模型 | 測試集 | 一般 115 | 低分 15 | 那 9 張 | 訓練集 517 | 差距 |
|---|---|---|---|---|---|---|---|
| 對照組 | `base2` | 0.782 | 0.860 | 0.180 | 0.003 | 0.966 | 0.184 |
| 對照組 | `base3` | 0.791 | 0.874 | 0.156 | 0.005 | 0.967 | 0.175 |
| 搬移（動機） | `moved` | 0.837\* | 0.853\* | 0.542\* | 0.962 | 0.968 | 0.130 |
| 搬移（動機） | `shift_moved` | 0.872\* | 0.895\* | 0.442\* | 0.789 | 0.936 | 0.064 |
| 資料增強 | `shift` | **0.818** | 0.895 | 0.233 | 0.089 | 0.939 | 0.120 |
| 資料增強 | `shift_r2` | **0.818** | 0.895 | 0.225 | 0.070 | 0.936 | 0.118 |
| 資料增強 | `ssr` | 0.822 | 0.902 | 0.209 | 0.062 | 0.929 | 0.107 |
| 資料增強 | `ssr_int` | 0.818 | 0.894 | 0.234 | 0.070 | 0.926 | 0.108 |
| 通用正則化（Dropout、雜訊） | `drop10` | 0.793 | 0.870 | 0.207 | 0.000 | 0.965 | 0.172 |
| 通用正則化（Dropout、雜訊） | `drop30` | 0.796 | 0.869 | 0.238 | 0.058 | 0.959 | 0.163 |
| 通用正則化（Dropout、雜訊） | `drop30_r2` | 0.780 | 0.859 | 0.175 | 0.001 | 0.964 | 0.183 |
| 通用正則化（Dropout、雜訊） | `speckle` | 0.795 | 0.865 | 0.255 | 0.114 | 0.964 | 0.169 |
| 平移增強 + Dropout | `shift_drop10` | 0.815 | 0.895 | 0.204 | 0.076 | 0.935 | 0.120 |
| 平移增強 + Dropout | `shift_drop30` | 0.818 | 0.893 | 0.238 | 0.110 | 0.934 | 0.116 |
| Ψ 加權 | `psi8w3n` | 0.804 | 0.882 | 0.203 | 0.016 | 0.959 | 0.155 |
| Ψ 加權 | `psi8w3n_shift` | 0.810 | 0.892 | 0.186 | 0.022 | 0.928 | 0.118 |

測試集 = 130 張；低分 15 = baseline 測試集 Dice < 0.5；那 9 張 = 其中 Dice < 0.2 者；差距 = 訓練集 − 測試集。
\* 搬移模型的測試集只剩 121 張，那 9 張在訓練集（看過），不能直接和其他列比較。

## 3. 成對比較 — [aug_BUSI_summary.csv](results/analysis/aug_BUSI_summary.csv)

測試集逐張配對 Wilcoxon；Δ = 模型 − 對照。搬移比較用 nine（那 9 張）與 remaining（其餘 121 張）。

| 類別 | 比較（comparison） | 對照 → 模型 | 測試集 Δ | p | 那 9 張 Δ |
|---|---|---|---|---|---|
| 對照組 | `noise_noaug` | base2 → base3（不加增強的重訓雜訊） | +0.009 | 0.70 | +0.003 |
| 搬移（動機） | `moved_noaug` | base2 → moved | −0.003（121 張） | 0.69 | +0.960 |
| 搬移（動機） | `moved_shift` | shift → shift_moved | −0.001（121 張） | 0.95 | +0.700 |
| 搬移（動機） | `moved_shift` | moved → shift_moved | +0.035（121 張） | 3.1e-4 | −0.173 |
| 資料增強 | `noise_shift` | shift → shift_r2（加平移的重訓雜訊） | −0.001 | 0.46 | −0.019 |
| 資料增強 | `shift` | base2 → shift | **+0.037** | **1.3e-4** | +0.086 |
| 資料增強 | `shift` | base3 → shift | **+0.027** | **0.0023** | +0.083 |
| 資料增強 | `shift_r2` | base2 → shift_r2 | **+0.036** | **4.5e-5** | +0.067 |
| 資料增強 | `shift_r2` | base3 → shift_r2 | **+0.027** | **0.0016** | +0.064 |
| 資料增強 | `ssr` | shift → ssr | +0.004 | 0.57 | −0.026 |
| 資料增強 | `ssr` | shift_r2 → ssr | +0.004 | 0.80 | −0.007 |
| 資料增強 | `ssr_int` | ssr → ssr_int | −0.004 | 0.68 | +0.008 |
| 通用正則化（Dropout、雜訊） | `drop10` | base2 → drop10 | +0.011 | 0.32 | −0.003 |
| 通用正則化（Dropout、雜訊） | `drop10` | base3 → drop10 | +0.002 | 0.80 | −0.005 |
| 通用正則化（Dropout、雜訊） | `drop30` | base2 → drop30 | +0.015 | 0.14 | +0.055 |
| 通用正則化（Dropout、雜訊） | `drop30` | base3 → drop30 | +0.005 | 0.39 | +0.052 |
| 通用正則化（Dropout、雜訊） | `noise_drop30` | drop30 → drop30_r2（Dropout 30% 的重訓雜訊） | −0.016 | 0.22 | −0.057 |
| 通用正則化（Dropout、雜訊） | `drop30_r2` | base2 → drop30_r2 | −0.002 | 0.65 | −0.001 |
| 通用正則化（Dropout、雜訊） | `drop30_r2` | base3 → drop30_r2 | −0.011 | 0.23 | −0.004 |
| 通用正則化（Dropout、雜訊） | `speckle` | base2 → speckle | +0.013 | 0.54 | +0.111 |
| 通用正則化（Dropout、雜訊） | `speckle` | base3 → speckle | +0.004 | 0.83 | +0.108 |
| 平移增強 + Dropout | `shift_drop10` | shift → shift_drop10 | −0.004 | 0.11 | −0.013 |
| 平移增強 + Dropout | `shift_drop10` | shift_r2 → shift_drop10 | −0.003 | 0.12 | +0.007 |
| 平移增強 + Dropout | `shift_drop30` | shift → shift_drop30 | −0.001 | 0.75 | +0.021 |
| 平移增強 + Dropout | `shift_drop30` | shift_r2 → shift_drop30 | 0.000 | 0.17 | +0.040 |
| Ψ 加權 | `psi8_noaug` | base2 → psi8w3n | **+0.022** | **0.03** | +0.013 |
| Ψ 加權 | `psi8_noaug` | base3 → psi8w3n | +0.013 | 0.17 | +0.010 |
| Ψ 加權 | `psi8_shift` | shift → psi8w3n_shift | −0.008 | 0.29 | −0.067 |
| Ψ 加權 | `psi8_shift` | shift_r2 → psi8w3n_shift | −0.008 | 0.09 | −0.048 |

完整（含一般、低分、訓練集各組）與逐張前後：[aug_BUSI_summary.csv](results/analysis/aug_BUSI_summary.csv)、[aug_BUSI_percase.csv](results/analysis/aug_BUSI_percase.csv)。

## 4. 為什麼是平移 — [sweep_BUSI_summary.csv](results/analysis/sweep_BUSI_summary.csv)

![平移掃描](results/analysis/shift_sweep_BUSI.png)

U-KAN 把影像縮小 32 倍（5 次 ×2），而官方增強只有翻轉和旋轉 90°，所以每張影像只在同一個 32 px 格子位置被看過。
不加平移增強時，平移量不是 32 的倍數 Dice 就下降，32、64 px 時幾乎回到原本；看過的 9 張下降得遠比一般訓練影像深。加了平移增強後曲線變平。

## 5. 擾動測試：看過的 9 張是學會還是死記 — [perturb_BUSI_summary.csv](results/analysis/perturb_BUSI_summary.csv)

影像和遮罩做同樣的變化後算 Dice；train_ref30 = 隨機 30 張一般訓練影像，用來量出變化本身的影響。

| 變化（輕度） | moved：9 張 | moved：一般 30 張 | base2：9 張（沒看過） |
|---|---|---|---|
| 不變化 | 0.962 | 0.969 | 0.003 |
| 翻轉、旋轉 90°（訓練時看過） | 0.910 | 0.949 | 0.025 |
| 平移 5% | 0.256 | 0.772 | 0.017 |
| 縮放 ±10% | 0.183 | 0.710 | 0.051 |
| 旋轉 ±10° | 0.030 | 0.744 | 0.010 |
| 亮度 ±15 | 0.951 | 0.964 | 0.024 |
| 對比 ±20% | 0.953 | 0.966 | 0.005 |
| 模糊 σ = 1 | 0.935 | 0.921 | 0.001 |

擾動測試的斑點雜訊（speckle）強度設太高，連一般影像都掉到 0.3，不採用（和第 6 節訓練時加的雜訊無關）。

## 6. 通用正則化（Dropout、雜訊）與平移增強的比較

相對 base3，測試集 drop10 +0.002（p = 0.80）、drop30 +0.005（p = 0.39）、drop30_r2 −0.011（p = 0.23）、speckle +0.004（p = 0.83），都在重訓雜訊範圍內。
drop30 重訓一次（drop30_r2）後，測試集 0.796 → 0.780、低分 15 張 0.238 → 0.175：drop30 原本那點改善沒有重現，是雜訊。兩次 Dropout 30% 訓練相差 0.016，遠大於兩次平移增強訓練的差距（0.0005）。
訓練與測試的差距：drop10 0.172、drop30 0.163 / 0.183、speckle 0.169，平移增強 0.120（base2 0.184）。
speckle 在低分 15 張比 base2 +0.075（p = 0.02）、比 base3 +0.100（p = 0.13）；只訓練一次，drop30 的例子顯示這種程度的差異可能不會重現。
Dropout 也沒有改善對平移的敏感：一般訓練影像平移 12 px 時，base2 0.794、drop10 0.814、drop30 0.821，shift 0.939（[sweep_BUSI_summary.csv](results/analysis/sweep_BUSI_summary.csv)，`group = train_ref30`）。
針對已知弱點的正則化（平移增強）有效且可重現；通用正則化（Dropout、雜訊）與強度類增強都沒有顯著效果。

## 7. 低分 15 張逐張 — [low_dice_BUSI_wide.csv](results/analysis/low_dice_BUSI_wide.csv)

每個模型對 15 張低分影像（baseline 測試集 Dice < 0.5）的 Dice，全部用 last；baseline = seed2981 best（定義低分用）。moved、shift_moved 的「那 9 張」在訓練集（看過）。

| 影像 | 那 9 張 | baseline | base2 | base3 | moved | shift_moved | shift | shift_r2 | ssr | ssr_int | drop10 | drop30 | drop30_r2 | speckle | shift_drop10 | shift_drop30 | psi8w3n | psi8w3n_shift |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `benign (247)` | 是 | 0.00 | 0.00 | 0.00 | 0.97 | 0.68 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `benign (367)` | 是 | 0.00 | 0.00 | 0.00 | 0.98 | 0.96 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `benign (116)` | 是 | 0.00 | 0.00 | 0.00 | 0.96 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `benign (236)` | 是 | 0.00 | 0.00 | 0.00 | 0.99 | 0.91 | 0.00 | 0.16 | 0.20 | 0.20 | 0.00 | 0.00 | 0.00 | 0.00 | 0.30 | 0.00 | 0.00 | 0.00 |
| `malignant (198)` | 是 | 0.01 | 0.01 | 0.05 | 0.97 | 0.90 | 0.02 | 0.05 | 0.28 | 0.29 | 0.00 | 0.00 | 0.00 | 0.00 | 0.06 | 0.13 | 0.05 | 0.16 |
| `benign (257)` | 是 | 0.02 | 0.00 | 0.00 | 0.96 | 0.95 | 0.32 | 0.16 | 0.00 | 0.00 | 0.00 | 0.45 | 0.00 | 0.42 | 0.25 | 0.41 | 0.00 | 0.00 |
| `benign (223)` | 是 | 0.03 | 0.01 | 0.00 | 0.97 | 0.94 | 0.34 | 0.02 | 0.00 | 0.00 | 0.00 | 0.07 | 0.00 | 0.51 | 0.06 | 0.43 | 0.00 | 0.00 |
| `malignant (105)` | 是 | 0.05 | 0.00 | 0.00 | 0.92 | 0.89 | 0.07 | 0.20 | 0.00 | 0.04 | 0.00 | 0.00 | 0.00 | 0.03 | 0.01 | 0.00 | 0.01 | 0.00 |
| `malignant (106)` | 是 | 0.08 | 0.00 | 0.00 | 0.94 | 0.87 | 0.05 | 0.04 | 0.08 | 0.11 | 0.00 | 0.00 | 0.01 | 0.06 | 0.02 | 0.01 | 0.09 | 0.03 |
| `benign (353)` |  | 0.13 | 0.65 | 0.28 | 0.89 | 0.87 | 0.91 | 0.91 | 0.91 | 0.89 | 0.85 | 0.88 | 0.35 | 0.68 | 0.92 | 0.90 | 0.84 | 0.90 |
| `benign (299)` |  | 0.17 | 0.26 | 0.27 | 0.25 | 0.26 | 0.25 | 0.26 | 0.26 | 0.24 | 0.25 | 0.26 | 0.26 | 0.25 | 0.26 | 0.28 | 0.26 | 0.24 |
| `malignant (116)` |  | 0.24 | 0.23 | 0.23 | 0.22 | 0.23 | 0.25 | 0.26 | 0.25 | 0.22 | 0.23 | 0.24 | 0.22 | 0.23 | 0.22 | 0.25 | 0.23 | 0.24 |
| `benign (408)` |  | 0.25 | 0.27 | 0.32 | 0.78 | 0.30 | 0.20 | 0.20 | 0.21 | 0.28 | 0.55 | 0.43 | 0.50 | 0.31 | 0.04 | 0.21 | 0.21 | 0.22 |
| `benign (315)` |  | 0.41 | 0.82 | 0.71 | 0.66 | 0.56 | 0.63 | 0.67 | 0.53 | 0.82 | 0.76 | 0.74 | 0.82 | 0.86 | 0.51 | 0.50 | 0.89 | 0.55 |
| `benign (131)` |  | 0.48 | 0.45 | 0.47 | 0.45 | 0.43 | 0.45 | 0.44 | 0.42 | 0.42 | 0.47 | 0.50 | 0.47 | 0.47 | 0.43 | 0.43 | 0.48 | 0.44 |

15 張可分成三類：

1. **位置找錯（那 9 張）**：沒看過的模型幾乎都是 0；任何資料增強、Dropout 或雜訊最高只到 0.51，而且不同模型、不同次訓練改善的不是同一張。只有搬進訓練集（moved）才到 0.92–0.99。
2. **每個模型都一樣低（3 張）**：`benign (299)` 約 0.25、`malignant (116)` 約 0.23、`benign (131)` 約 0.44，所有模型幾乎相同，連 moved 也一樣。換模型、換訓練方式都不變，問題可能在影像或標註本身（需要看圖確認）。
3. **不穩定（3 張）**：`benign (353)`、`benign (408)`、`benign (315)` 在不同模型之間差很多（例如 353：base2 0.65、base3 0.28、所有平移增強模型約 0.90；408：0.04–0.78）。

每個模型相對 base2 的平均前後（low_dice 15 張、nine 9 張、low_other 6 張）：[low_dice_BUSI_summary.csv](results/analysis/low_dice_BUSI_summary.csv)；逐張前後：[low_dice_BUSI_percase.csv](results/analysis/low_dice_BUSI_percase.csv)。

### 7.1 低分但不在那 9 張的 6 張

沒有任何模型能整體提升這 6 張：15 個模型相對 base2 的平均變化在 −0.065 到 +0.096 之間，p 全部 ≥ 0.16；光是 base2 重訓成 base3 就差 −0.065。

每張影像在 15 個模型的情況（[low_other_BUSI_case_summary.csv](results/analysis/low_other_BUSI_case_summary.csv)，前 = base2）：

| 影像 | base2 | base3 | 15 個模型平均 | 最低–最高 | 升 / 降（模型數） | 解讀 |
|---|---|---|---|---|---|---|
| `benign (353)` | 0.65 | 0.28 | 0.80 | 0.28–0.92 | 13 / 2 | 被改善：所有平移增強模型都約 0.87–0.92 |
| `benign (408)` | 0.27 | 0.32 | 0.32 | 0.04–0.78 | 8 / 7 | 雜訊：每次訓練差很多，沒有固定方向 |
| `malignant (116)` | 0.23 | 0.23 | 0.23 | 0.22–0.26 | 6 / 9 | 不動：所有模型都約 0.23 |
| `benign (131)` | 0.45 | 0.47 | 0.45 | 0.42–0.50 | 6 / 9 | 不動：所有模型都約 0.45 |
| `benign (299)` | 0.26 | 0.27 | 0.26 | 0.24–0.28 | 8 / 7 | 不動：所有模型都約 0.26 |
| `benign (315)` | 0.82 | 0.71 | 0.68 | 0.50–0.89 | 2 / 13 | 變差：平移增強模型降到 0.50–0.67 |

- 每個模型的平均前後：[low_other_BUSI_summary.csv](results/analysis/low_other_BUSI_summary.csv)
- 逐張前後：[low_other_BUSI_percase.csv](results/analysis/low_other_BUSI_percase.csv)
- 一張一列、每個模型一欄：[low_other_BUSI_wide.csv](results/analysis/low_other_BUSI_wide.csv)

**看圖**（[results/examples/low_other/](results/examples/low_other/)；每張圖 = 原圖、標註、8 個模型的 last：base2、base3、shift、shift_r2、ssr、drop10、drop30、speckle；程式 [overlay_low.py](code/overlay_low.py)）：

| 影像 | 圖上看到的 | 類型 |
|---|---|---|
| `benign (299)` | 標註只在上方一小塊；所有模型都圈到標註下方的大片暗區（後方聲影），只和標註重疊一部分 | 所有模型錯得一樣 |
| `malignant (116)` | 標註腫瘤貼著影像左邊緣；所有模型都圈右側相鄰的暗色圓形區域，只蓋到標註一角 | 所有模型錯得一樣 |
| `benign (131)` | 標註是一大塊；所有模型都只圈上半部較暗的部分，範圍偏小 | 所有模型錯得一樣 |
| `benign (353)` | 小腫瘤每個模型都找對；分數低是因為右上角多了假陽性小區塊（base2、base3、speckle），平移增強模型沒有 | 平移增強改善 |
| `benign (408)` | 除了標註區，模型還圈下方大片暗區，每個模型圈的範圍不同 | 不穩定 |
| `benign (315)` | 兩顆小腫瘤都找對；平移增強模型在旁邊多圈出暗色區塊 | 平移增強變差 |

前 3 張所有模型的輪廓幾乎一樣，問題不在訓練方式，而在模型與標註對「腫瘤範圍」的認定不同（是否包含聲影、影像邊緣），需要醫師確認標註。
後 3 張的錯誤來自多出來的暗色區塊，會隨模型和訓練次數變動。

![benign (299)](results/examples/low_other/benign%20%28299%29.png)
![malignant (116)](results/examples/low_other/malignant%20%28116%29.png)
![benign (131)](results/examples/low_other/benign%20%28131%29.png)

## 8. 失敗診斷（failure_diagnostics.py）— [results/diagnostics/](results/diagnostics/)

教授提供的 [failure_diagnostics.py](code/failure_diagnostics.py)（我們只加了以 `# [註解]` 開頭的中文註解，並刪掉第 1 行開頭多出的一個空格；程式本身逐字相同，自我測試仍全部 PASS）。測試集 130 張；機率圖由 [make_diag_npz.py](code/make_diag_npz.py) 產生，前處理與 predict_busi.py 相同；
seed2981 = 產生 Ψ 與加權清單的 baseline，三部分都做；base2、shift 只做第 1 部分。執行：[run_diag.sh](code/run_diag.sh)。

**執行流程**（Seg_UKAN 資料夾）：

| 步驟 | 程式 | 做什麼 |
|---|---|---|
| 0 | `failure_diagnostics.py --selftest` | 教授程式內建的合成資料測試，10 項全部 PASS：[selftest.txt](results/diagnostics/selftest.txt) |
| 1 | [make_diag_npz.py](code/make_diag_npz.py) | 載入模型，對測試集 130 張輸出機率圖 `probs`、標註 `gts`、預測 `preds`；`--features` 加入 Ψ1、Ψ6、Ψ8；`--grads` 用教授的 `extract_grads` 與訓練時的 loss（BCEDiceLoss）算每張影像的梯度：測試 130 張、加權清單 155 張（權重 3）、其他訓練影像 362 張（對照）；存成 .npz |
| 2 | `failure_diagnostics.py --npz … --delta 0.5 --tau … --shape-features psi1_convex psi6_cc` | 教授的程式，輸出 per_case.csv 與 summary.json |
| 3 | [name_cases.py](code/name_cases.py) | per_case.csv 的 `case` 原本是編號 0–129，換成影像名稱，並加上 `nine`（是否那 9 張） |

梯度對齊的 4,721 維版本另外用 `make_diag_npz.py --params decoder5,final` 產生（[run_busi_group.sh](code/run_busi_group.sh) 第 0b 步）。

**執行方法**（U-KAN 的 `Seg_UKAN` 資料夾、ukan 環境、需要 GPU；先把 `busi/code/` 的 failure_diagnostics.py、make_diag_npz.py、name_cases.py、run_diag.sh 複製到 Seg_UKAN）

一次跑完（自我測試 → seed2981 三部分 → base2、shift 第 1 部分 → 複製到本倉庫）：

```
nohup bash run_diag.sh > run_diag.log 2>&1 &
```

逐步執行（以 seed2981 為例；`FLIST` = Ψ8 加權清單，`MLIST` = 那 9 張的清單）：

```
FLIST=/mnt/data2t/BUSI/psi_lists/wcases_busi_psi8_rotation.csv
MLIST=/mnt/data2t/BUSI/psi_lists/moved_busi_dice02.csv

# 0. 自我測試
python failure_diagnostics.py --selftest

# 1. 產生 npz（機率圖、Ψ、梯度）→ outputs/diag/busi_UKAN_seed2981_best.npz
python make_diag_npz.py --name busi_UKAN_seed2981 --which best --features --grads --flag_list $FLIST

# 2. 教授的程式 → outputs/diag/seed2981_best/per_case.csv、summary.json
python failure_diagnostics.py --npz outputs/diag/busi_UKAN_seed2981_best.npz --out-dir outputs/diag/seed2981_best --delta 0.5 \
  --tau psi1_convex=1.0512699 --tau psi6_cc=0 --tau psi8_rotation=0.3315249 --shape-features psi1_convex psi6_cc

# 3. 編號換成影像名稱
python name_cases.py outputs/diag/busi_UKAN_seed2981_best.npz outputs/diag/seed2981_best/per_case.csv $MLIST
```

- 4,721 維：第 1 步加 `--params decoder5,final --out outputs/diag/busi_UKAN_seed2981_best_dec5.npz`，第 2、3 步的路徑改成 `_dec5`。
- 其他模型只做第 1 部分：第 1 步不加 `--features --grads`（例 `--name busi_UKAN_base2 --which last`），第 2 步只給 `--npz --out-dir --delta 0.5`。

| 參數 | 意思 |
|---|---|
| `--name`、`--which best / last` | 模型資料夾（outputs/ 底下）；用 model.pth（best）或 model_last.pth（last） |
| `--features` | 加入 Ψ1、Ψ6、Ψ8（第 3 部分需要） |
| `--grads`、`--params`、`--flag_list`、`--wfactor` | 算梯度（第 2 部分需要）：參數層（預設 final）、加權清單、權重（預設 3） |
| `--delta` | Dice < 0.5 算失敗 |
| `--tau` | Ψ 門檻（psi-weighted-ukan 的門檻；程式用「>」，所以「≥」的門檻減 1e-7） |
| `--shape-features` | 只由遮罩計算的 Ψ，用於偵測上限 |
| 其餘 | 教授程式預設：`--cand-thr 0.2`、`--score max`、`--hit-frac 0.3`、`--ks 1 2 3 5`、`--seed 0`、bootstrap 1,000 次 |

**教授程式的函式**（我們用到的設定寫在括號內）：

| 函式 | 作用 |
|---|---|
| `dice` | 兩個二值遮罩的 Dice |
| `gt_rank` | 機率 > 0.2 的連通區塊當候選，依區塊內最高機率排名；回傳第一個蓋到 ≥ 30% 標註面積的候選名次，沒有則為 ∞ |
| `recall_at_k` | 前 k 名候選內找得到腫瘤的比例（k = 1、2、3、5） |
| `failure_type` | Dice < 0.5 的影像分類：第 1 名命中 = delineation、第 2 名以後命中 = wrong-choice、都沒命中 = missed |
| `alignment` | 測試影像梯度 g_x 與加權清單梯度的對齊：rho_max（最像單張的 cos）、nn_index（最像的是哪張）、rho_G（與加權和 G 的 cos）、A = ⟨g_x, G⟩、gain_x_M = A²/(2‖G‖²)（A > 0 才算）、coverage |
| `extract_grads` | PyTorch 輔助：逐張算 loss 對指定參數的梯度並攤平（預設最後 2 個參數張量 = U-KAN 的 `final`，17 維；我們另用 decoder5 + final；loss = 訓練時的 BCEDiceLoss；未用隨機投影） |
| `auroc` | Mann-Whitney AUROC，分數越高越可能失敗 |
| `auroc_ci` | 失敗、非失敗兩組分別 bootstrap 1,000 次的 95% 信賴區間 |
| `flag_stats` | 門檻 τ（分數 > τ 即標記）下的 TPR、FPR、precision、標記張數 |
| `youden_tau` | 未給門檻時在同一份資料上找 TPR − FPR 最大的門檻（偏樂觀；我們有給門檻，沒用到） |
| `analyse` | 主流程：Dice、失敗、候選名次、失敗類型、標註內最高機率；有梯度時算對齊與對照（從對照影像抽與清單同樣張數）；有 Ψ 時算 AUROC、門檻統計、各失敗類型被抓到的比例；有 `--shape-features` 時算偵測上限（形狀 Ψ 標到多少失敗、未被標到的影像中其他 Ψ 的 AUROC） |
| `_write_outputs` | 寫出 per_case.csv（每張一列）與 summary.json |
| `_blob`、`_synthetic`、`selftest` | 產生答案已知的合成資料，檢查 10 項結果是否等於預設答案 |
| `main` | 命令列入口：讀 .npz → `analyse` → 寫檔 |

### 8.1 候選區域與失敗類型

候選 = 機率 > 0.2 的連通區塊，依區塊內最高機率排名；某候選蓋到 ≥ 30% 的標註面積才算命中。
delineation = 第 1 名候選就命中但 Dice 低；wrong-choice = 命中的是第 2 名以後；missed = 沒有候選命中。

| 模型 | 失敗（Dice < 0.5） | delineation | wrong-choice | missed | recall@1 = @5（失敗） |
|---|---|---|---|---|---|
| seed2981（baseline，best） | 15 / 130 | 6 | 0 | 9 | 0.40 |
| base2（last） | 19 / 130 | 6 | 0 | 13 | 0.32 |
| shift（last） | 14 / 130 | 7 | 0 | 7 | 0.50 |

- **wrong-choice 都是 0**，recall@1 到 recall@5 都一樣：腫瘤若不在第 1 名候選，也不在任何候選裡。保留第 2、3 名候選（top-2、top-3）救不回任何一張。
- **seed2981 的 15 張失敗剛好分成兩類**：那 9 張都是 missed，另外 6 張都是 delineation（位置對、範圍錯）。
- **missed 有兩種**：3 張標註內最高機率 < 0.2，模型完全沒看到（`benign (247)`、`benign (116)`、`benign (236)`）；另外 6 張標註內有高機率像素，但那個區塊只蓋到不到 30% 的腫瘤（`benign (223)`、`benign (257)`、`malignant (106)`、`benign (367)`、`malignant (105)`、`malignant (198)`）。
- **平移增強把 missed 從 13 張（base2）降到 7 張**：`benign (257)`、`benign (223)` 從 missed 變成 delineation（找到位置，範圍仍不對）。

### 8.2 Ψ 偵測失敗的能力（seed2981）

| Ψ | AUROC（95% CI） | 門檻 | 抓到的失敗 | 誤報率 | precision | delineation 抓到 | missed 抓到 |
|---|---|---|---|---|---|---|---|
| psi1_convex | 0.85（0.74–0.94） | 1.051 | 0.80 | 0.31 | 0.25 | 0.83 | 0.78 |
| psi6_cc | 0.71（0.58–0.84） | 0 | 0.53 | 0.11 | 0.38 | 0.33 | 0.67 |
| psi8_rotation | 0.90（0.81–0.97） | 0.3315 | 0.93 | 0.21 | 0.37 | 1.00 | 0.89 |

- Ψ8 最好（AUROC 0.90）：6 張 delineation 全抓到，9 張 missed 抓到 8 張。
- 形狀特徵（Ψ1、Ψ6，只由預測遮罩計算）合起來抓到 87% 的失敗，誤報率 37%；兩者都沒標到的影像中只剩 2 張失敗，在這群裡 Ψ8 的 AUROC 是 0.98。
- 門檻與 psi-weighted-ukan 的 test_BUSI_selection.csv 相同（failure_diagnostics 用「>」，所以「≥」的門檻略降 1e-7；抓到的張數與該檔一致）。

### 8.3 梯度對齊（seed2981）

測試失敗影像的梯度 g_x 與 Ψ8 加權清單（155 張訓練影像，權重 ×3）的梯度和 G 比較：rho_G = cos(g_x, G)，A = ⟨g_x, G⟩ > 0 表示朝 G 走一小步會降低這張的 loss。
對照 = 從其他 362 張訓練影像中隨機抽 155 張（與加權清單同樣張數，權重 1；教授程式的做法）。用兩組參數各算一次：教授程式預設的輸出層 final（17 維），以及最後一個 decoder 加輸出層（decoder5 + final，4,721 維，`make_diag_npz.py --params decoder5,final`）。

| | 17 維 rho_G | 17 維 A > 0 | 4,721 維 rho_G | 4,721 維 A > 0 |
|---|---|---|---|---|
| 15 張失敗 vs 加權清單 | −0.40 | 5 / 15 | −0.37 | 4 / 15 |
| 　其中那 9 張（missed） | −0.55 | 1 / 9 | −0.52 | 1 / 9 |
| 　其中另外 6 張（delineation） | −0.17 | 4 / 6 | −0.15 | 3 / 6 |
| 15 張失敗 vs 隨機對照(隨機 155 張沒加權的訓練集影像) | −0.18 | | −0.29 | |
| 115 張非失敗 vs 加權清單 | +0.21 | 74 / 115 | +0.13 | 74 / 115 |

- 兩組參數結果一致：加權清單的梯度方向和測試失敗**大多相反**，和非失敗影像同向。依一階近似，加重這份清單不會降低測試失敗的 loss，和實驗結果一致（被加權的訓練影像變好，但沒有轉移到測試集）。
- 那 9 張最明顯：9 張中只有 1 張 A > 0。
- 用 4,721 維時隨機對照也是 −0.29，和加權清單（−0.37）相差不大：不是 Ψ 選錯了影像，而是一般訓練影像整體就把模型推離這些失敗。訓練集缺少這類影像，第 9 節用分組搬移直接驗證。
- 每張失敗都找得到方向相近的單張訓練影像（rho_max 平均：17 維 0.73、4,721 維 0.63），但加總後被抵消。
- A 的大小隨參數數量與 G 的總權重改變，兩組之間不能直接比較，只比較正負與 rho_G。
- 結果：[seed2981_best/](results/diagnostics/seed2981_best/)（17 維）、[seed2981_best_dec5/](results/diagnostics/seed2981_best_dec5/)（4,721 維）。

## 9. 分組搬移：困難樣本是同一類嗎？ — [group_BUSI_summary.csv](results/analysis/group_BUSI_summary.csv)

moved 把 9 張全部搬進訓練集能到 0.96，但第 5 節顯示那是死記。如果這 9 張是同一類影像，學會其中 6 張應該能帶動另外 3 張。
把 9 張分成 3 組，每個模型把另外 6 張搬進訓練集（訓練 523、測試 124），只看留在測試集的 3 張；其他設定與 moved 相同（官方增強，`--move_to_train`）。
分組清單：[group_lists/](results/group_lists/)；腳本：[run_busi_group.sh](code/run_busi_group.sh)、[analyze_group.py](code/analyze_group.py)。

**留在測試集的 3 張**（last；moved = 9 張都在訓練集）：

| 模型 | 影像 | base2 | 分組模型 | moved |
|---|---|---|---|---|
| moved_g1 | `benign (247)` | 0.000 | 0.000 | 0.968 |
| moved_g1 | `benign (223)` | 0.010 | **0.756** | 0.971 |
| moved_g1 | `malignant (198)` | 0.014 | 0.004 | 0.967 |
| moved_g2 | `benign (257)` | 0.000 | **0.915** | 0.962 |
| moved_g2 | `malignant (105)` | 0.000 | 0.000 | 0.921 |
| moved_g2 | `benign (116)` | 0.000 | 0.000 | 0.959 |
| moved_g3 | `malignant (106)` | 0.000 | 0.089 | 0.940 |
| moved_g3 | `benign (367)` | 0.000 | 0.000 | 0.983 |
| moved_g3 | `benign (236)` | 0.000 | 0.000 | 0.987 |

**每個模型的平均**：

| 模型 | 留下 3 張 | ≥ 0.5 | 搬進去的 6 張 | 其他 121 張（base2 0.840） |
|---|---|---|---|---|
| moved_g1 | 0.253 | 1 / 3 | 0.845 | 0.840 |
| moved_g2 | 0.305 | 1 / 3 | 0.966 | 0.853 |
| moved_g3 | 0.030 | 0 / 3 | 0.801 | 0.854 |

- **9 張中 7 張沒被帶起來**：看過另外 6 張困難影像，留下的 3 張多半仍是 0。這 7 張彼此不是同一類，每張都是訓練集中沒有的樣子。
- **只有 `benign (223)`、`benign (257)` 被帶起來**（0.76、0.92）。這兩張也正是平移增強能部分改善的兩張（第 7 節 0.32–0.34；第 8.1 節從 missed 變 delineation），和訓練集的距離比較近。
- **`benign (116)` 連搬進訓練集都學不穩**：moved 0.959，但 moved_g1 0.264、moved_g3 0.000、shift_moved 0.000。它在第 8.1 節是標註內最高機率 < 0.2 的 3 張之一。
- 其他 121 張：0.840 / 0.853 / 0.854，在重訓雜訊範圍內（base2 → base3 相差約 0.01）。
- 對應兩個假設：那 9 張主要是「沒見過」（訓練集缺少這類影像，而且彼此也不同類），不是一般化不足；一般化不足（過擬合）確實存在，但影響的是其他影像，平移增強可以改善（第 2、3 節）。

逐張：[group_BUSI_percase.csv](results/analysis/group_BUSI_percase.csv)（每個模型 9 列，包含搬進去的 6 張）。

## 10. 推論時換模型：只看 H-SAM 的 Ψ8 — [gate_simple_BUSI_summary.csv](results/gating/gate_simple_BUSI_summary.csv)

H-SAM 對照組 `ctrl` 平均比 U-KAN 對照組 `base2` 好（0.8281 vs 0.7818），但 130 張中有 45 張是 U-KAN 比較好。想法：H-SAM 自己看起來不穩定時，就改用 U-KAN。
程式：[gate_simple.py](code/gate_simple.py)（在工作站的 H-SAM 資料夾執行）；H-SAM 與 U-KAN 皆為 last，模型與結果見 [psi-weighted-hsam](https://github.com/OwenWu930302/psi-weighted-hsam)。

**規則**
- H-SAM ctrl 的 Ψ8 > τ（或預測是空的）→ 改用 U-KAN base2；否則用 H-SAM ctrl。
- Ψ8 = 影像轉 15° 再預測、轉回後與原預測的 1 − Dice，不需要標註。
- τ = H-SAM ctrl 在訓練集 517 張的 Ψ8 第 50 / 60 / 70 / 80 / 90 百分位（70% 與加權清單「前 30%」的定義相同）。只用訓練集，測試集沒有參與。
- 標註只在最後評估：Dice 在 256×256 計算；p = 與只用 H-SAM 的 Wilcoxon 配對檢定。

**結果**（測試集 130 張）

| 門檻 | τ | 訓練集 > τ | 改用 U-KAN | 換對 / 換錯 | 平均 Dice | 和只用 H-SAM 比 | p | Dice < 0.5 |
|---|---|---|---|---|---|---|---|---|
| 只用 H-SAM ctrl | — | — | 0 | — | 0.8281 | — | — | 14 |
| 只用 U-KAN base2 | — | — | 130 | 45 / 82 | 0.7818 | −0.0463 | < 0.001 | 19 |
| 50% | 0.0383 | 258 | 69 | 23 / 43 | 0.7922 | −0.0359 | 0.003 | 19 |
| 60% | 0.0443 | 207 | 63 | 20 / 40 | 0.7929 | −0.0352 | 0.003 | 19 |
| **70%** | 0.0536 | 155 | 49 | 14 / 32 | 0.7999 | **−0.0282** | 0.008 | 18 |
| 80% | 0.0641 | 104 | 41 | 11 / 27 | 0.8005 | −0.0276 | 0.009 | 18 |
| 90% | 0.0991 | 52 | 26 | 6 / 17 | 0.8087 | −0.0194 | 0.031 | 15 |

![gate_simple](results/gating/gate_simple_BUSI.png)

**圖怎麼讀**
- 左圖：Dice 的分布（每 0.1 一格，柱子 = 幾張測試影像）。橘 = 全部只用 H-SAM ctrl；綠 = 用 90% 門檻（26 張改用 U-KAN）。換了之後，Dice 接近 0 的影像從 5 張變 9 張，0.9 以上從 82 張變 79 張；Dice < 0.5 從 14 張變 15 張。
- 右圖：每種做法的平均 Dice。橘 = 全部只用 H-SAM，綠 = 5 個門檻，藍 = 全部只用 U-KAN；5 個門檻都比只用 H-SAM 低。
- 被換掉的 26 張（90% 門檻）：H-SAM 平均 0.550，換成 U-KAN 後 0.453。

**結論**
- 每個門檻都比只用 H-SAM 差，而且都顯著；門檻越低（換越多張）越差。
- 換錯的約為換對的 2 倍：H-SAM 的 Ψ8 高的影像，U-KAN 通常也做不好。Ψ8 能抓出 H-SAM 會不會失敗（psi-weighted-hsam 第 7 節 AUROC 0.92），但不代表換成 U-KAN 會比較好。

**補充：90% 門檻（「前 10%」）是什麼意思**
- 90% 門檻 = H-SAM 在訓練集 517 張的 Ψ8 由小排到大，第 90% 位置的值（τ = 0.0991）；訓練集中 Ψ8 高於它的是最高的 10%（52 張）。
- 套用到測試集時，Ψ8 高於 τ 的有 26 張（20%），比 10% 多：測試影像 H-SAM 沒看過，Ψ8 整體比訓練集高。門檻是固定的數值，不是「測試集的前 10%」。
- 5 個門檻中 90% 最高（0.8087），但仍低於完全不換（0.8281）；趨勢是換越少越好。90% 是看了測試集結果才知道最高，正式採用的門檻應事先決定（例如與加權清單相同的 70%）。

### 10.1 所有模型的比較 — [models_overview_BUSI.csv](results/analysis/models_overview_BUSI.csv)

![models](results/analysis/models_overview_BUSI.png)

- 測試集 130 張，last，Dice 都在 256×256 計算；深色 = 對照組；* = 與 H-SAM 對照組的 Wilcoxon 配對檢定 p < 0.05。
- U-KAN（藍）：base2（對照組）、base3（原版重訓）、三個 Ψ 專家（[psi-weighted-ukan](https://github.com/OwenWu930302/psi-weighted-ukan)）；H-SAM（橘）：ctrl（對照組）、base（官方 loss）、三個 Ψ 專家（[psi-weighted-hsam](https://github.com/OwenWu930302/psi-weighted-hsam)）；綠：上面 5 個門檻。
- 所有 U-KAN 模型都顯著低於 H-SAM 對照組；H-SAM 的 4 個模型與對照組差 −0.005 到 +0.001，都不顯著；Ψ8 門檻換模型在每個門檻都顯著較差。
- 程式：[models_overview.py](code/models_overview.py)（讀 psi-weighted-ukan、psi-weighted-hsam 的逐張結果與本資料夾的 gate_simple_BUSI_summary.csv）。

## 11. 異質化：教授的兩模型檢查 — [pairs_routing_BUSI.csv](results/gating/pairs_routing_BUSI.csv)

**問題**：不看標註時，能不能把一部分影像交給 U-KAN、其他交給 H-SAM，讓平均 Dice 比單用較好的模型高？
**方法**：教授 [failure_diagnostics.py](code/failure_diagnostics.py) 新增的 `--two-model` 模式（routing_theory 第 D 部分；本資料夾的版本 = 教授的新版 + 中文註解，自我測試全部通過）。
程式：[pairs_routing.py](code/pairs_routing.py)（所有 U-KAN × H-SAM 兩兩配對）、[make_two_model_npz.py](code/make_two_model_npz.py)（對照組一對的輸入）；都在工作站的 H-SAM 資料夾執行。
測試集 130 張，last；兩個模型的預測遮罩與標註都縮到 256×256（最近鄰）再算 Dice。標註只用來評估與估計 W，分組與換模型的規則都不看標註。

**教授的程式做什麼**（A = U-KAN、B = H-SAM；每張的 L = 1 − Dice）

| 步驟 | 算什麼 | 白話 |
|---|---|---|
| 1 | W = L_A − L_B | 每張影像 H-SAM 比 U-KAN 好多少（> 0 = H-SAM 好） |
| 2 | 上限 = ½（E\|W\| − \|E W\|） | 假設知道答案、每張都挑對，比單用較好的模型多多少 |
| 3 | 分組 | 用不看標註的特徵分組；這裡用 dJ = 兩個模型預測遮罩的 Jaccard 距離（兩個模型意見差多少），分成 < 0.05、0.05–0.15、> 0.15 三組 |
| 4 | D_k = 第 k 組的平均 W | 這一組該交給誰 |
| 5 | 安全規則（定理 D4） | 預設用整體較好的模型；只有某組的 D_k 信賴界（Hoeffding，α = 0.1）確定偏向另一個模型，才把那一組換過去 |
| 6 | 交叉驗證增益（5 折） | 4 折決定換哪幾組、1 折評估，輪流做完；「直接規則」= 不加信賴界，D_k 偏向哪邊就換哪邊 |
| 7 | 分割驗證（推論 D5） | 一半影像決定規則，另一半證明增益的下界 > 0 |
| — | 命題 D1 | 每一組都是同一個模型比較好時，分組換模型的增益一定是 0 |

**11.1 對照組一對**（U-KAN base2 × H-SAM ctrl；完整輸出：[two_model_base2_ctrl/](results/gating/two_model_base2_ctrl/) 的 `summary.json`、`per_case.csv`）

| U-KAN base2 | H-SAM ctrl | 平均 W | p | 上限 | 平均 dJ | 安全規則換的組 | 交叉驗證增益 | 分割驗證 |
|---|---|---|---|---|---|---|---|---|
| 0.7818 | 0.8281 | +0.046 | < 0.001 | +0.014 | 0.247 | 0 | 0 | 未通過 |

- H-SAM 平均好 0.046；就算每張都挑對，也只比單用 H-SAM 多 0.014。
- 安全規則沒有任何一組有把握換成 U-KAN，所以結果就是單用 H-SAM。

**11.2 全部配對**（U-KAN 22 個 × H-SAM 11 個 = 242 對）

U-KAN：base2、base3、Ψ 專家（w3n、w10n、w20n 各 3 個）、資料增強與通用正則化（第 0 節，`drop1` / `drop3` = 表中的 drop10 / drop30）。
H-SAM：ctrl、base、三個 Ψ 專家，以及 6 個特徵 loss 模型（[psi-weighted-hsam 第 8 節](https://github.com/OwenWu930302/psi-weighted-hsam)）。
下表每個 H-SAM 一列，彙整它和 22 個 U-KAN 的配對；「換完最高」= 較好的單一模型 + 直接規則的交叉驗證增益，取 22 對中最高的。

| H-SAM | 單用 Dice | 上限（最大） | 直接規則增益 > 0 | 其中信賴下界 > 0 | 換完最高 | 安全規則 / 分割驗證通過 |
|---|---|---|---|---|---|---|
| ctrl（對照組） | 0.8281 | 0.021 | 0 | 0 | 0.8281 | 0 / 0 |
| base | 0.8292 | 0.023 | 2 | 0 | 0.8305 | 0 / 0 |
| psi1w3n | 0.8244 | 0.029 | 0 | 0 | 0.8244 | 0 / 0 |
| psi6w3n | 0.8228 | 0.023 | 1 | 0 | 0.8236 | 0 / 0 |
| psi8w3n | 0.8233 | 0.026 | 0 | 0 | 0.8233 | 0 / 0 |
| ctrl_tc1 | 0.8309 | 0.019 | 0 | 0 | 0.8309 | 0 / 0 |
| **psi8w3n_tc1** | **0.8387** | 0.017 | 0 | 0 | **0.8387** | 0 / 0 |
| ctrl_el1 | 0.8331 | 0.022 | 4 | 0 | 0.8353 | 0 / 0 |
| psi8w3n_el1 | 0.8346 | 0.021 | 3 | 0 | 0.8352 | 0 / 0 |
| ctrl_star5h | 0.8184 | 0.031 | 19 | 13 | 0.8362 | 0 / 0 |
| psi1w3n_star5h | 0.8151 | 0.034 | 20 | 13 | 0.8256 | 0 / 0 |

- **242 對都沒有通過安全規則或分割驗證。**
- 不加安全門檻時，信賴下界 > 0 的 26 對全部是配上兩個星形先驗模型：這兩個 H-SAM 本身較弱（0.815–0.818），換一部分給 U-KAN 才有進步。
- 換完最高 0.8362（ctrl_star5h），仍低於單用最好的 H-SAM psi8w3n_tc1（0.8387）；H-SAM 越好，上限越小（psi8w3n_tc1 只有 0.017），可以換的空間越少。
- 結論：在 BUSI 上，換模型只能補救較弱的 H-SAM，贏不過最好的單一模型。測試集只有 130 張，也不足以證明 0.02–0.03 這麼小的增益（routing_theory 的備註）。

**11.3 H-SAM 兩兩配對**（21 個 H-SAM = 210 對，[pairs_hsam_BUSI.csv](results/gating/pairs_hsam_BUSI.csv)，程式 [pairs_routing_hsam.py](code/pairs_routing_hsam.py)，規則同上）
- 210 對都沒有通過安全規則或分割驗證；上限最大 0.028。
- 不加安全門檻時 82 對的增益 > 0，14 對的信賴下界 > 0，換完最高 0.8428；同時比 210 對，這個數量和隨機出現的差不多，不能當成有效。

## 12. 教授的 JEPA 六步流程 — [jepa_BUSI.csv](results/jepa/jepa_BUSI.csv)

**問題**：先用沒有標註的影像做 JEPA 預訓練，再找出失敗影像、合成類似的困難影像、訓練專家，最後讓「看起來會失敗」的影像交給專家，能不能被證明有幫助？（routing_theory 第 E 部分）
**程式**：教授的 [jepa_expert_pipeline.py](code/jepa_expert_pipeline.py)、[jepa_pipeline_utils.py](code/jepa_pipeline_utils.py)（本資料夾的版本 = 教授的版本 + 中文 `# [註解]`；只改一行 `case_embeddings` 的 return，標 `[fix]`，清單為空時不出錯；自我測試通過）；資料轉換 [prep_busi_jepa.py](code/prep_busi_jepa.py)、執行 [run_jepa_busi.sh](code/run_jepa_busi.sh)（在工作站的 `~/桌面/JEPA` 執行）。
**設定**：全部用教授的預設值，只改 `oof_epochs=60`（預設 30 時 5 折中有 3 折 Dice 為 0，合成步驟記憶體不足）。BUSI 切分同 U-KAN：訓練 413、驗證 104（分成 D1 52 張選擇、D2 52 張認證）、測試 130；影像縮到 256×256 灰階，Dice 在 256×256 上計算。4 組消融：有 / 無 JEPA 預訓練 × 有 / 無合成。

**模型規模**：小型 ViT 編碼器（6 層、192 維、3 個注意力頭、patch 16 → 16×16 格，約 270 萬個參數）；預測器 3 層、96 維；分割模型 = 同一個編碼器 + 反卷積 decoder。

| 步驟 | 函式 | 做什麼 |
|---|---|---|
| 1 JEPA 預訓練 | `pretrain_jepa`、`JEPA.loss` | 遮 4 個區塊，學生只看剩下的，預測器猜被遮區塊的特徵，和老師（學生的 EMA）看完整影像的特徵比 SmoothL1；用訓練 + 驗證 517 張、不用標註、100 epoch → `jepa.pt` |
| 2 anchor | `SegNet`、`train_seg` | 編碼器從第 1 步的學生初始化，一般分割訓練 60 epoch |
| 3 找失敗 | `oof_failures` | 5 折交叉，每折重新訓練、預測沒看過的那一折；Dice < 0.5 = 失敗 |
| 4 合成 | `synthesize_case`、`select_synthetic` | 失敗影像抹掉原腫瘤、貼上別張的腫瘤（縮放、旋轉、降低對比）；只留 anchor 也失敗、特徵接近、梯度一致的 |
| 5 專家 | `train_seg`（加權 + L2-SP） | 從 anchor 繼續：失敗 ×3 + 合成 ×1 + 正常 ×1，15 epoch |
| 6 分流與認證 | `route_and_certify` | 旗標（驚訝度 + TTA 不一致度，不看標註）高的交給專家；D1 選門檻、D2 算 Hoeffding 下界（δ = 0.1），下界 > 0 才算認證通過 |

**12.1 結果**（測試集 130 張；κ、W1 = [failure_diagnostics.py](code/failure_diagnostics.py) `--coverage`）

| 組別 | JEPA | 合成 | anchor | 專家（全部用） | 分流 | 交給專家 | 測試失敗張數 | OOF 平均 / 失敗張數 | 保留的合成 | 旗標 AUROC（D2） | D2 增益 | 下界 | 認證 | κ 覆蓋率 | W1 / 雜訊底線 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 有 | 有 | 0.524 | 0.506 | 0.530 | 18% | 57 | 0.530 / 164 | 629 | 0.69（合併） | −0.008 | −0.31 | 否 | 5% | 9.2 / 14.2 |
| nosyn | 有 | 無 | 0.536 | 0.532 | 0.536 | 32% | 52 | 0.414 / 219 | 0 | 0.65（合併） | +0.001 | −0.30 | 否 | 0% | — |
| nojepa | 無 | 有 | **0.654** | 0.614 | 0.650 | 9% | 33 | 0.359 / 242 | 927 | 0.86（TTA） | −0.001 | −0.30 | 否 | 0% | 18.4 / 25.4 |
| nojepa_nosyn | 無 | 無 | 0.650 | 0.648 | 0.653 | 33% | 36 | 0.357 / 241 | 0 | **0.96**（TTA） | −0.001 | −0.30 | 否 | 50% | — |

- **anchor 只有 0.52–0.65**：小型 ViT 從零學分割、只有 413 張訓練影像；同一份測試集上 H-SAM 對照組是 0.828、U-KAN 是 0.782。
- **JEPA 預訓練讓 anchor 變差**（0.524 對 0.654）；但 5 折交叉的 OOF 平均反而較高（0.530 對 0.359），可能是每折訓練影像更少（約 330 張）時，預訓練才有幫助。
- **專家都比 anchor 差**，分流和 anchor 只差 −0.004 到 +0.006。
- **沒有一組通過認證**：D2 只有 52 張，Hoeffding 的扣除量 √(2 ln(1/δ) / n) = 0.30，增益要超過 0.30 Dice 才可能證明；實際增益在 ±0.01。
- **旗標**：不用 JEPA 時只用 TTA 不一致度，AUROC 反而較高（0.86、0.96）；加上 JEPA 的驚訝度後降到 0.65–0.69。
- **合成影像的特徵很接近真正的失敗影像**（W1 9.2，低於失敗影像彼此之間的 14.2），但梯度覆蓋率只有 5%（κ 中位數 1.07 > 0.7）：像，但對失敗影像的訓練方向沒有幫助。沒有合成的兩組 W1 沒有意義，不列。

**12.2 延伸：第 1 步的編碼器當 H-SAM 的老師**：把 full 組的 `jepa.pt` 老師凍結，訓練 H-SAM 時多加一個 JEPA loss（小老師教大學生），測試 Dice 0.8280 → 0.8341，加 Ψ8 加權 0.8386（都不顯著），見 [psi-weighted-hsam](https://github.com/OwenWu930302/psi-weighted-hsam) 第 10 節。

## 13. 多個 H-SAM 合用：門檻、樹狀、投票 — [tree_vote_BUSI.csv](results/gating/tree_vote_BUSI.csv)

**問題**：Ψ 加權的專家對困難影像較好、對一般影像較差；不同 loss 救回的困難影像也不同。不再訓練，只把現有的 H-SAM 合起來用，能不能比單一模型好？
模型都來自 [psi-weighted-hsam](https://github.com/OwenWu930302/psi-weighted-hsam)（last）；規則都先固定，不看測試集調整。困難樣本 = 對照組 `ctrl` 的 Dice < 0.5（14 張）；官方原版 H-SAM 在這 14 張就能救回 2 張（見該倉庫 README 最前面的說明），要明顯超過才算有效。

![tree_vote](results/gating/tree_vote_BUSI.png)

**圖怎麼讀**：灰 = 單一模型，藍 = 合用；左 = 測試集 Dice 與 p（和對照組比，Wilcoxon，沒有做多重比較校正），右 = 困難 14 張的平均與救回（≥ 0.5）張數；虛線 = 對照組。橫軸有放大。

| 做法 | 怎麼做 | 測試集 Dice | 比對照組 | p | 困難 14 張 | 救回 |
|---|---|---|---|---|---|---|
| 單一模型 | 對照組 `ctrl` | 0.8280 | — | — | 0.212 | 0 |
| 單一模型 | `psi8w3n_tc1`（Ψ8 加權 + 旋轉一致性） | 0.8388 | +0.0107 | 0.18 | 0.290 | 4 |
| 門檻 | Ψ8 超過門檻 → `psi8w3n`，否則 `ctrl` | 0.8257 | −0.0023 | 0.88 | 0.253 | 3 |
| 門檻 | Ψ8 超過門檻 → `psi8w3n_tc1`，否則 `ctrl` | 0.8397 | +0.0116 | 0.03 | 0.290 | 4 |
| 樹狀 | 依序 Ψ8 → Ψ1 → Ψ6，第一個超過的交給該 Ψ 的專家（加權 + 旋轉） | 0.8397 | +0.0116 | 0.04 | 0.290 | 4 |
| 投票 | Ψ1、Ψ6、Ψ8 三個專家（加權 + 旋轉） | 0.8358 | +0.0077 | 0.15 | 0.273 | 3 |
| 投票 | Ψ8 加權的旋轉、彈性變形、JEPA 三個模型 | 0.8410 | +0.0129 | 0.07 | 0.318 | 4 |
| **投票** | **10 個 Ψ8 加權模型** | **0.8434** | **+0.0154** | 0.09 | **0.328** | 4 |

- 門檻 = 加權清單的最小值（Ψ1、Ψ8）與 > 0（Ψ6），用 `ctrl` 自己的預測算 Ψ，不看標註：Ψ8 標記 46 張、任一 Ψ 58 張，14 張困難樣本全部被 Ψ8 標記。
- **門檻的好處是穩，不是高**：沒被標記的影像維持對照組的結果，所以和對照組比的 p 較小；但和單用 `psi8w3n_tc1` 只差 +0.0009（p = 0.73）。
- **樹狀沒有比單一門檻好**：Ψ8 已經標到全部困難樣本，Ψ1、Ψ6 只多分到 12 張；和隨機分給三個專家比也不顯著（單尾 p = 0.15）。
- **投票最高**：10 個模型單獨的平均約 0.832，投票後 0.8434，不必挑哪個模型最好；和最好的單一模型比 +0.0047（p = 0.47），還不能說顯著較好。
- 共試了十多種規則，p = 0.03 經多重比較校正後不顯著。

**13.1 逐張選專家** — [stable_expert_BUSI.csv](results/gating/stable_expert_BUSI.csv)

J = Ψ8 加權 + JEPA、R = Ψ8 加權 + 旋轉一致性、E = Ψ8 加權 + 彈性變形。每個模型算兩個不看標註的分數：旋轉分數（Ψ8）與彈性分數（影像彈性變形後預測有沒有跟著變，[score_elastic_hsam.py](code/score_elastic_hsam.py)），換成各自訓練集中的百分位再比。

| 規則 | 測試集 Dice | 比 J | p |
|---|---|---|---|
| 只用 J | 0.8386 | — | — |
| 分數高的交給對應專家（J 的旋轉或彈性百分位 ≥ 0.7 時） | 0.8389 | +0.0003 | 0.70 |
| 標記影像選三個模型中最穩定的 | 0.8379 | −0.0007 | 0.68 |
| 標記影像隨機選（期望值） | 0.8375 | −0.0011 | — |
| 標記影像每張都選對（用到標註，上限） | 0.8593 | +0.0206 | — |

- 選「最穩定的」只贏過 53.5% 的隨機選法：困難樣本在三個模型上大多都很不穩定（百分位多在 0.95 以上），分數能找出困難影像，但分不出誰會畫對。
- 不看標註抓 J 的失敗（11 張，[disagree_auroc_BUSI.csv](results/gating/disagree_auroc_BUSI.csv)）：Ψ8 0.87、彈性分數 0.92、三個模型的不一致程度 0.90；差距的信賴區間都包含 0。
- 檔名加 `_ctrl_el1` 的是把 E 換成沒有加權的彈性變形模型；這個模型是看過測試結果才知道較好，只當補充（三個模型投票 0.8442）。

## 14. 症狀樹：不同的問題交給不同的特徵 loss 專家 — [tree_loss_BUSI.csv](results/gating/tree_loss_BUSI.csv)

**問題**：第 13 節的樹用不同的 Ψ 加權、同一種 loss（旋轉）。不同的特徵 loss 擅長的影像不同，能不能依對照組「畫錯的樣子」決定交給哪一個？

**方法**（換資料集或模型時步驟相同，程式 [tree_loss_hsam.py](code/tree_loss_hsam.py)）
1. 對照組先預測。Ψ8 沒超過門檻 → 直接用對照組。
2. 超過的，由上往下看症狀，第一個符合的就走那個分支：預測面積小（訓練集最小的 30%）→ 畫成好幾塊（Ψ6 > 0）→ 輪廓凹凸（Ψ1 ≥ 門檻）→ 其餘。
3. 每個分支交給一個專家：5 個候選都是 Ψ8 加權，各加一種 loss（JEPA、旋轉一致性、彈性變形、Tversky、Boundary）；選**訓練集同一分支平均 Dice 最高**的。

門檻與專家都由訓練集決定，測試時不需要標註。

**門檻怎麼算**：官方原版 H-SAM 預測 517 張訓練影像，取最極端的 30%（約 155 張）。Ψ8 由大排到小 → ≥ 0.0594；預測面積由小排到大 → < 8,314 像素（約直徑 103 像素的圓）；Ψ1 由大排到小 → ≥ 1.060。
訓練集分組：Ψ8 沒超過 362 張（不用專家）；超過 155 張 = 太小 59、好幾塊 23、輪廓凹凸 49、其餘 24。

**專家怎麼選**：每個專家預測同一組的訓練影像，各自平均 Dice，最高的負責這一組。例：「好幾塊」23 張，Boundary 0.903、JEPA 0.889、Tversky 0.855、旋轉 0.847、彈性變形 0.828 → 選 Boundary。全部分數見 14.2 的表（5 個專家 = Ψ8 那幾列）。

![tree_flow](results/gating/tree_loss_BUSI_flow.png)

| 每個分支的專家怎麼決定 | 太小 | 好幾塊 | 輪廓凹凸 | 其餘 | 測試集 Dice | 比對照組 | p | 困難 14 張 | 救回 |
|---|---|---|---|---|---|---|---|---|---|
| 對照組 | — | — | — | — | 0.8280 | — | — | 0.212 | 0 |
| 不分支：全部 JEPA | JEPA | JEPA | JEPA | JEPA | 0.8397 | +0.0117 | 0.12 | 0.322 | 4 |
| 不分支：全部旋轉 | 旋轉 | 旋轉 | 旋轉 | 旋轉 | 0.8397 | +0.0116 | 0.03 | 0.290 | 4 |
| 不分支：全部彈性變形 | 彈性 | 彈性 | 彈性 | 彈性 | 0.8371 | +0.0091 | 0.31 | 0.315 | 4 |
| 不分支：全部 Tversky | Tversky | Tversky | Tversky | Tversky | 0.8414 | +0.0133 | 0.005 | 0.280 | 2 |
| 不分支：全部 Boundary | Boundary | Boundary | Boundary | Boundary | 0.8350 | +0.0069 | 0.60 | 0.284 | 4 |
| 依 loss 的用途事先指定 | Tversky | JEPA | Boundary | 旋轉 | 0.8317 | +0.0037 | 0.74 | 0.268 | 3 |
| **訓練集挑（採用）** | **JEPA** | **Boundary** | **JEPA** | **JEPA** | **0.8444** | **+0.0164** | **0.03** | **0.337** | **5** |
| 測試集挑（偏樂觀，只當上限） | JEPA | Tversky | Tversky | JEPA | 0.8485 | +0.0204 | — | 0.331 | 3 |
| 測試集 5 折挑（200 次平均） | JEPA | Tversky | Tversky | JEPA | 0.8384 | +0.0104 | — | — | — |

- **採用的樹是目前不看測試集挑選的做法中最高的**，比只用一個專家（不分支）高 0.003–0.009，但這部分的差距不顯著（和全部 JEPA 比 p = 0.15，和全部 Tversky 比 p = 0.95）。
- 救回的 5 張：`malignant (105)` 0.00 → 0.72、`benign (223)` 0.00 → 0.65、`benign (257)` 0.14 → 0.64、`benign (367)` 0.46 → 0.69、`malignant (60)` 0.48 → 0.56（其中 `benign (367)` 官方原版就救得回來）。`benign (236)` 從 0.47 變成 0.00。
- **進步集中在少數影像**：拿掉進步最多的 3 張（105、223、257），平均差距剩 +0.002；差距的 95% 信賴區間為 −0.001 到 +0.036。

![tree_hard](results/gating/tree_loss_BUSI_hard.png)

**圖怎麼讀**：每一列一張困難樣本，黑框 = 救回（≥ 0.5）；最右邊一欄是症狀樹，右側是比對照組多或少、走哪個分支與用哪個專家；紅色虛線以上 = 樹救回的影像。

![tree_loss](results/gating/tree_loss_BUSI.png)

**圖怎麼讀**：每一列一個分支（一種問題），每一欄一個專家；大數字 = 測試集平均 Dice，小數字 = 比對照組多或少，藍 = 變好、紅 = 變差；實線框 = 訓練集選的（採用），虛線框 = 測試集最好的。
- **好幾塊**是最該改進的地方：14 張困難樣本有 9 張在這裡，最好的專家也只有 0.587。
- **輪廓凹凸**：五個專家幾乎都沒有幫助，缺少適合的方法。
- **太小**：JEPA（+0.099）與旋轉（+0.074）最有效。

**14.1 用教授的 failure_diagnostics.py 檢查**（[diag_tree_hsam.py](code/diag_tree_hsam.py)）

錯誤類型 — [tree_loss_BUSI_diag.csv](results/gating/tree_loss_BUSI_diag.csv)（定義同 H-SAM 倉庫的 `diag_BUSI.csv`；全部 <loss> = 超過門檻的都交給同一個專家）

| 模型 | 失敗 | 範圍錯 delineation | 選錯位置 wrong-choice | 沒找到 missed |
|---|---|---|---|---|
| 對照組 | 14 | 9 | 1 | 4 |
| 全部 JEPA | 11 | 8 | 0 | 3 |
| 全部旋轉 | 10 | 5 | 1 | 4 |
| 全部彈性變形 | 11 | 5 | 2 | 4 |
| 全部 Tversky | 12 | 6 | 1 | 5 |
| 全部 Boundary | 11 | 4 | 0 | 7 |
| **症狀樹** | **10** | **4** | **0** | **6** |

- 失敗從 14 張降到 10 張（和全部旋轉相同），範圍錯減少最多；沒找到多 2 張，其中 `malignant (158)` 原本正常，交給「好幾塊」分支的 Boundary 專家後才失敗。

分組梯度 — [tree_loss_BUSI_grad.csv](results/gating/tree_loss_BUSI_grad.csv)：在對照組上，同症狀的訓練影像是否比不同症狀的更能幫助測試影像（rho_G 的差）
- **沒有支持分組**：同症狀 − 不同症狀 = −0.090（標記的 46 張，單尾 p = 0.91）、−0.001（失敗的 14 張，p = 0.57）。
- 對 14 張失敗影像，四組訓練影像都是反方向（−0.34 到 −0.83），和對照組整份 Ψ8 清單的結果（−0.56）一致。
- 這個檢查只用最後一層的梯度與 H-SAM 原本的 loss（CE + Dice），沒有檢查各專家的特徵 loss，所以不能說明專家選得對或錯；但「依症狀分組」目前只有 Dice 的結果支持，沒有梯度的支持。

**14.2 專家增加到 15 個（Ψ8、Ψ1、Ψ6 × 5 種 loss）** — [tree_loss_BUSI15.csv](results/gating/tree_loss_BUSI15.csv)

選法不變（訓練集同一分支平均 Dice 最高），結果是 **0.8256，低於 5 個專家的 0.8444，也低於對照組 0.8280**。
訓練集平均 Dice（樹用這張表挑，粗體 = 選到的專家）— [tree_loss_BUSI15_train.csv](results/gating/tree_loss_BUSI15_train.csv)

| 組別 | 張數 | 加權 | JEPA | 旋轉 | 彈性變形 | Tversky | Boundary |
|---|---|---|---|---|---|---|---|
| 太小 | 59 | Ψ8 | **0.899** | 0.881 | 0.881 | 0.883 | 0.889 |
|  |  | Ψ1 | 0.873 | 0.850 | 0.866 | 0.854 | 0.871 |
|  |  | Ψ6 | 0.887 | 0.828 | 0.869 | 0.870 | 0.893 |
| 好幾塊 | 23 | Ψ8 | 0.889 | 0.847 | 0.828 | 0.855 | 0.903 |
|  |  | Ψ1 | 0.892 | 0.827 | 0.838 | 0.851 | 0.897 |
|  |  | Ψ6 | 0.919 | 0.888 | 0.896 | 0.914 | **0.924** |
| 輪廓凹凸 | 49 | Ψ8 | 0.903 | 0.883 | 0.868 | 0.892 | 0.897 |
|  |  | Ψ1 | **0.911** | 0.891 | 0.873 | 0.892 | 0.900 |
|  |  | Ψ6 | 0.842 | 0.730 | 0.793 | 0.826 | 0.836 |
| 其餘 | 24 | Ψ8 | **0.933** | 0.925 | 0.919 | 0.927 | 0.925 |
|  |  | Ψ1 | 0.900 | 0.843 | 0.869 | 0.892 | 0.889 |
|  |  | Ψ6 | 0.914 | 0.831 | 0.896 | 0.905 | 0.900 |

測試集平均 Dice（粗體 = 樹選的專家）— [tree_loss_BUSI15_leaf.csv](results/gating/tree_loss_BUSI15_leaf.csv)

| 組別 | 張數 | 加權 | 對照組 | JEPA | 旋轉 | 彈性變形 | Tversky | Boundary |
|---|---|---|---|---|---|---|---|---|
| 太小 | 8 | Ψ8 | 0.789 | **0.888** | 0.863 | 0.824 | 0.794 | 0.780 |
|  |  | Ψ1 |  | 0.792 | 0.796 | 0.710 | 0.778 | 0.792 |
|  |  | Ψ6 |  | 0.855 | 0.808 | 0.790 | 0.824 | 0.848 |
| 好幾塊 | 19 | Ψ8 | 0.505 | 0.539 | 0.553 | 0.553 | 0.587 | 0.571 |
|  |  | Ψ1 |  | 0.506 | 0.551 | 0.603 | 0.583 | 0.479 |
|  |  | Ψ6 |  | 0.497 | 0.490 | 0.538 | 0.539 | **0.457** |
| 輪廓凹凸 | 11 | Ψ8 | 0.646 | 0.646 | 0.652 | 0.642 | 0.667 | 0.632 |
|  |  | Ψ1 |  | **0.622** | 0.687 | 0.652 | 0.646 | 0.644 |
|  |  | Ψ6 |  | 0.658 | 0.663 | 0.656 | 0.666 | 0.657 |
| 其餘 | 8 | Ψ8 | 0.808 | **0.820** | 0.804 | 0.814 | 0.799 | 0.794 |
|  |  | Ψ1 |  | 0.792 | 0.801 | 0.792 | 0.780 | 0.800 |
|  |  | Ψ6 |  | 0.820 | 0.821 | 0.800 | 0.814 | 0.817 |

選到的專家在測試集的名次（15 個中）：太小第 1、好幾塊第 15、輪廓凹凸第 15、其餘第 3。

- 「好幾塊」分支選到 Ψ6 + Boundary：訓練集 0.924（15 個中最高），測試集 0.457（最低）。Ψ6 加權的就是這些訓練影像，訓練集分數偏高。
- 所以**用訓練集的 Dice 挑專家並不可靠**，5 個專家的 0.8444 也可能有運氣成分，只能當初步結果；之後要用模型沒看過的影像來挑。

**限制**：分支方式是在 BUSI 的測試結果已知之後才設計的，每個分支只有 8–19 張，p 值沒有做多重比較校正。要把同樣的步驟固定，用在其他資料集與模型上驗證。

## CSV 欄位（以實際一列說明）

- `aug_BUSI_models.csv`：`augmentation,busi_UKAN_shift,busi_UKAN_shift,517,flip+rot90 + shift32,0.0000,none,130,0.8184,0.8949,0.2326,0.0889,no,0.9389,0.1204` = 類別、模型（表中名稱）、訓練資料夾名稱、訓練張數、資料增強、Dropout、Ψ 加權、測試張數、測試集、一般、低分、那 9 張、9 張是否在訓練集、訓練集、差距。
- `aug_BUSI_summary.csv`：`augmentation,shift,busi_UKAN_base2,busi_UKAN_shift,all,130,0.7818,0.8184,0.0366,78,48,1.3e-04` = 模型類別、比較名稱、對照、模型、組別、張數、對照分數、模型分數、Δ、升的張數、降的張數、p。
- `aug_BUSI_percase.csv`：`noise_noaug,busi_UKAN_base2,busi_UKAN_base3,benign (116),test,yes,yes,0.0000,0.0000,0.0000` = 比較、對照、模型、影像、所在切分、是否低分、是否那 9 張、對照 Dice、模型 Dice、Δ。
- `low_dice_BUSI_percase.csv`：`control,busi_UKAN_base3,benign (223),test,yes,0.0289,0.0100,0.0000,-0.0100` = 模型類別、模型、影像、該模型中這張在測試集還是訓練集、是否那 9 張、baseline Dice、對照組 base2 的 Dice、該模型的 Dice、差。
- `low_dice_BUSI_summary.csv`：每個模型一組三列（low_dice、nine、low_other），第一欄為模型類別，欄位同 aug_BUSI_summary，另有 `n_above_05` = 該模型 Dice ≥ 0.5 的張數。
- `low_other_BUSI_case_summary.csv`：`benign (353),0.1256,0.6494,0.2837,14,0.8299,0.2837,0.9176,0.6340,0.1805,13,1,13` = 影像、baseline（seed2981 的 best epoch，用來定義低分）、base2 與 base3（兩次原版訓練的 last）、模型數（base2 以外的 14 個）、這些模型的平均 / 最低 / 最高 / 最高−最低、相對 base2 的平均變化、比 base2 高的模型數、比 base2 低的模型數、Dice ≥ 0.5 的模型數。`low_other_BUSI_percase.csv`、`_wide.csv`、`_summary.csv` 的欄位同 low_dice 的對應檔。
- `perturb_BUSI_percase.csv`：`busi_UKAN_moved,nine,malignant (198),rotate,1,10,+,0.0303,7572,5241` = 模型、組別、影像、變化、強度（1 輕 / 2 中 / 3 重）、數值、方向、Dice、預測像素、標註像素。`sweep_BUSI_percase.csv` 另有 `prob_gt`（標註區域內的平均預測機率）。

- `group_BUSI_summary.csv`：`g1,busi_UKAN_moved_g1,benign (247); benign (223); malignant (198),3,0.0079,0.2532,0.9688,1,0.8450,0.8398,0.8402` = 組別、模型、留在測試集的 3 張、張數、這 3 張的 base2 平均、分組模型平均、moved 平均、分組模型 ≥ 0.5 的張數、搬進去的 6 張在分組模型的平均、其他 121 張的 base2 平均、分組模型平均。
- `group_BUSI_percase.csv`：`g1,busi_UKAN_moved_g1,benign (223),yes,0.0100,0.9711,0.7560,0.7460` = 組別、模型、影像、是否留在測試集、base2、moved、分組模型、分組模型 − base2。
- `gate_simple_BUSI_summary.csv`：`psi8_gate_simple,0.7000,0.0536,155,130,49,14,32,0.7999,0.9221,18,-0.0282,0.0076` = 方法（always_hsam / always_ukan / psi8_gate_simple）、分位數、門檻 τ、訓練集 > τ 的張數、測試張數、改用 U-KAN 的張數、換對、換錯、平均 Dice、中位數、< 0.5 張數、和只用 H-SAM 的差、p。
- `models_overview_BUSI.csv`：`U-KAN,base2,yes,,130,0.7818,19,-0.0463,0.0000` = 類別、模型、是否對照組、備註（門檻的 τ 與換了幾張）、測試張數、平均 Dice、< 0.5 張數、和 H-SAM 對照組的差、p。
- `gate_simple_BUSI_percase.csv`：每張測試影像一列：H-SAM Ψ8、H-SAM 預測為空、H-SAM Dice、U-KAN Dice、兩者的差（U-KAN − H-SAM）、各門檻是否改用 U-KAN（`use_ukan_q50`…`use_ukan_q90`，1 = 換）。
- `pairs_routing_BUSI.csv`：`base2,ctrl,0.7818,0.8281,0.8281,0.0463,0.0000,0.0739,0.0138,0.2466,B,0,,0.0000,…` = U-KAN 模型、H-SAM 模型、U-KAN Dice、H-SAM Dice、較好的單一模型、平均 W、Wilcoxon p、平均 \|W\|、上限、平均 dJ、預設模型（A = U-KAN、B = H-SAM）、安全規則換的組數、換的組；其後為交叉驗證增益（安全規則 `cf_gain_safe` 與 95% 信賴區間、直接規則 `cf_gain_plugin` 與 95% 信賴區間）、分割驗證是否通過、估計增益、下界。
- `results/diagnostics/*/per_case.csv`：每張測試影像一列，`is_failure`（Dice < 0.5）、`failure_type`、`gt_rank`（命中的候選名次）、`gt_max_prob`（標註內最高機率）、梯度對齊（`rho_max`、`rho_G`、`A`…，只有 seed2981 有）、`flag_psi*`（是否被該 Ψ 標記）。
- `tree_vote_BUSI.csv`：規則、測試集 Dice、和 `ctrl` 的差與 p、和 `psi8w3n_tc1` 的差與 p、困難 14 張平均、救回張數、全部 130 張中 < 0.5 的張數。`_percase`：每張影像是否困難、樹狀分給哪個 Ψ、三個 Ψ、各模型與各規則的 Dice。
- `stable_expert_BUSI.csv`：規則、測試集 Dice、和 J 的差與 p、困難 14 張平均與救回、< 0.5 張數、交給 R / E 的張數、比 J 好 / 差超過 0.01 的張數。`_percase`：每張影像三個模型的 Dice、兩種規則的選擇、不穩定程度。
- `tree_loss_BUSI.csv`：決定方式（`all <loss>` = 不分支、`prior` = 事先指定、`train` = 訓練集挑、`best_test` = 測試集挑、`cv` = 測試集 5 折挑、`oracle` = 逐張選最好）、四個分支的專家、測試集 Dice、比對照組、p、困難 14 張平均與救回、< 0.5 張數。`_leaf`：每個分支的張數（測試、困難、訓練）、對照組與五個專家的平均 Dice。`_percase`：每張影像的分支、症狀分數、各專家與各規則的 Dice。

## 重新產生分析

兩個倉庫 clone 在同一層，於 psi-discussion 根目錄執行：

```
python busi/code/make_busi_results.py --busi_repo ../psi-weighted-ukan --disc .
```

第 10 節（在工作站的 H-SAM 資料夾、hsam 環境執行，結果寫到本資料夾的 results/gating/）：

```
python predict_hsam.py --lora_ckpt ../outputs/busi_HSAM_ctrl/<資料夾>/epoch_249.pth --data ../data/busi --out ../outputs/gate/hsam_ctrl_last --psi   # H-SAM ctrl 的 Ψ8（psi-weighted-hsam 的 hsam_extension）
python gate_simple.py --hsam ../outputs/gate/hsam_ctrl_last
```

第 10.1 節長條圖（psi-discussion 根目錄，三個倉庫 clone 在同一層）：

```
python busi/code/models_overview.py --hsam_repo ../psi-weighted-hsam --ukan_repo ../psi-weighted-ukan
```

第 11 節（工作站的 H-SAM 資料夾、hsam 環境；failure_diagnostics.py、pairs_routing.py、make_two_model_npz.py 放在同一個資料夾）：

```
python pairs_routing.py                       # 242 對 → results/gating/pairs_routing_BUSI.csv
python make_two_model_npz.py                  # 對照組一對（U-KAN base2 × H-SAM ctrl）的輸入
python failure_diagnostics.py --two-model --npz ../outputs/diag/two_model_BUSI.npz --out-dir ../outputs/diag/two_model_dJ --bins dJ=0.05,0.15 --default B --alpha 0.1 --bound hoeffding --cv 5
```

第 12 節（工作站的 `~/桌面/JEPA`，hsam 環境；SET 改教授的預設值，不給 = 全部預設）：

```
SET="oof_epochs=60" nohup bash run_jepa_busi.sh > run_jepa_busi.log 2>&1 &   # 4 組 → runs/<組>/report.json、jepa_BUSI.csv
```

第 13 節（工作站的 H-SAM 資料夾、hsam 環境；程式放在同一個資料夾）：

```
python score_elastic_hsam.py       # 彈性分數（要用顯示卡）→ outputs/busi_HSAM_<模型>/elastic_last.csv
python stable_expert_hsam.py       # 逐張選專家、不一致偵測
python tree_vote_hsam.py           # 門檻、樹狀、投票
python busi/code/plot_tree_vote_hsam.py   # 圖（psi-discussion 根目錄）
```

第 14 節（程式放在 H-SAM 資料夾，不用顯示卡；換資料集或模型時改 `--prefix`、`--name`、`--experts` 等參數）：

```
python tree_loss_hsam.py
python diag_tree_hsam.py                 # 14.1 錯誤類型與分組梯度（用 run_diag_feat_hsam.sh 存的結果）
python busi/code/plot_tree_loss_hsam.py   # 圖（psi-discussion 根目錄）
```
