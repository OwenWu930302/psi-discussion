#!/bin/bash
# 門檻選模型（gating）：推論時每張影像不看標註，決定用 H-SAM 還是 U-KAN
#   1. U-KAN（ukan 環境）：訓練集 + 測試集的預測與 Ψ8 → outputs/gate/ukan_base2_last/（不動 U-KAN 原本的 outputs）
#   2. H-SAM（hsam 環境）：同上，用既有的 predict_hsam.py --psi → outputs/gate/hsam_ctrl_last/
#      兩步都會檢查 Dice 與原本 percase_last.csv 相同（確認是同一個模型、同樣的推論）
#   3. gate_select.py：訓練集定門檻 → 測試集選模型 → 結果寫到 psi-discussion/busi/results/gating/
# 預設比較兩個對照組（last）：U-KAN base2、H-SAM ctrl；可用 UK=、HS= 換模型
# 用法（H-SAM 資料夾）：nohup bash run_gate.sh > run_gate.log 2>&1 &
cd "$(dirname "$0")"
BASE=${BASE:-$(cd .. && pwd)}
REPO=${REPO:-$HOME/桌面/論文/psi-discussion/busi}
UKAN_DIR=${UKAN_DIR:-$HOME/桌面/BUSI/U-KAN/Seg_UKAN}
UK=${UK:-busi_UKAN_base2}
HS=${HS:-busi_HSAM_ctrl}
Q=${Q:-0.7}
G=$BASE/outputs/gate
UO=$G/ukan_${UK#busi_UKAN_}_last
HO=$G/hsam_${HS#busi_HSAM_}_last
CK=$(ls $BASE/outputs/$HS/*/epoch_249.pth 2>/dev/null | head -n 1)
for f in gate_psi_ukan.py gate_select.py predict_hsam.py $UKAN_DIR/outputs/$UK/model_last.pth $UKAN_DIR/outputs/$UK/percase_last.csv \
         $BASE/outputs/$HS/percase_last.csv "$CK" $BASE/data/busi/lists/test_vol.txt $HOME/桌面/論文/psi-weighted-nnunet/psi/run_all_psi.py $REPO; do
  [ -e "$f" ] || { echo "✗ 找不到 $f"; exit 1; }
done
step() { echo; echo "===== $1　$(date '+%m/%d %H:%M')"; }
same() {  # same <新 csv> <新欄位> <原 csv> <原 split 名稱>：逐張 Dice 是否與原本相同
  python -c "
import pandas as pd, sys
a = pd.read_csv('$1', encoding='utf-8-sig'); a = a[a.split == 'test'].set_index('case')['$2']
b = pd.read_csv('$3', encoding='utf-8-sig'); b = b[b.split == '$4'].set_index('case')['dice']
d = (a - b.reindex(a.index)).abs().max()
print(f'  與原本 percase_last.csv 的測試集 Dice 最大差 {d:.2e}（{len(a)} 張）')
sys.exit(0 if d < 1e-4 else '✗ 與原本結果不同，停止')" || exit 1
}
# nohup 的 bash 不會載入 ~/.bashrc，沒有 conda 指令 → 由 CONDA_EXE（conda 初始化時設定）找到 conda.sh
CB=${CONDA_BASE:-$(dirname "$(dirname "${CONDA_EXE:-/x/x/x}")")}
[ -f "$CB/etc/profile.d/conda.sh" ] || { echo "✗ 找不到 conda.sh（$CB），請用 CONDA_BASE=<anaconda 資料夾> bash run_gate.sh"; exit 1; }
source "$CB/etc/profile.d/conda.sh"

step "1. U-KAN $UK（last）：預測 + Ψ8"
conda activate ukan || exit 1
python gate_psi_ukan.py --ukan_dir $UKAN_DIR --name $UK --which last --out $UO || exit 1
same $UO/percase.csv dice256 $UKAN_DIR/outputs/$UK/percase_last.csv val

step "2. H-SAM $HS（epoch 249）：預測 + Ψ8"
conda activate hsam || exit 1
python predict_hsam.py --lora_ckpt "$CK" --data $BASE/data/busi --out $HO --psi || exit 1
same $HO/percase_last.csv dice $BASE/outputs/$HS/percase_last.csv test

step "3. 門檻選模型（q = $Q）"
python gate_select.py --hsam $HO --ukan $UO --repo $REPO --q $Q --hsam_name ${HS#busi_} --ukan_name ${UK#busi_} \
  --save_masks $G/pred_gated_${HS#busi_HSAM_}_${UK#busi_UKAN_} || exit 1
cp gate_psi_ukan.py gate_select.py run_gate.sh $REPO/code/
(cd $REPO && git add -A && git status --short)
step "全部完成"
