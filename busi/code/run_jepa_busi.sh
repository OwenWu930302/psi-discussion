#!/bin/bash
# 教授的 JEPA + 合成失敗影像 + 專家 + 門檻切換流程（routing_theory 第 E 部分），用在 BUSI
#   程式：jepa_expert_pipeline.py、jepa_pipeline_utils.py、failure_diagnostics.py（教授給的版本，含 --coverage）
#         jepa_expert_pipeline.py 只修一處：case_embeddings 輸入為空時回傳空陣列（標 [fix]；smoke 測試會在這裡當掉）
#   資料：prep_busi_jepa.py → busi_jepa.npz（測試集 = U-KAN、H-SAM 相同的 130 張；驗證集 104 張從訓練集切出）
#   設定：全部用教授程式的預設值（img 256、patch 16、JEPA 100 epoch、分割 60 epoch、OOF 5 折 × 30 epoch、專家 15 epoch）
#   改設定：SET="oof_epochs=60" nohup bash run_jepa_busi.sh …（BUSI 上 OOF 30 epoch 會讓 3/5 折學不起來）
#   2 × 2：full（JEPA + 合成）、nojepa、nosyn、nojepa_nosyn（教授程式說明裡的消融）
#   每個跑完再用 failure_diagnostics.py --coverage 算覆蓋率 κ 與 W1
# 用法（本資料夾、hsam 環境）：nohup bash run_jepa_busi.sh > run_jepa_busi.log 2>&1 &
# 進度：grep -a "=====\|✗\|done in" run_jepa_busi.log | tail -n 3
cd "$(dirname "$0")"
BUSI=${BUSI:-$HOME/桌面/BUSI/U-KAN/Seg_UKAN/inputs/busi}
DEV=${DEV:-cuda}
SET=${SET:-}   # 要改教授預設值時用，例如 SET="oof_epochs=60"（不給 = 全部用教授的預設值）
step() { echo; echo "===== $*　$(date '+%m/%d %H:%M')"; }
for f in jepa_expert_pipeline.py jepa_pipeline_utils.py failure_diagnostics.py prep_busi_jepa.py "$BUSI/images"; do
  [ -e "$f" ] || { echo "✗ 找不到 $f"; exit 1; }
done
python -c "import torch; print('torch', torch.__version__, 'GPU', torch.cuda.is_available())"
pgrep -f "python train.py|diag_npz_hsam.py" > /dev/null && { echo "✗ 還有 H-SAM 的訓練或診斷在跑，請等它跑完"; exit 1; }

step "0. 自我測試與 smoke 測試（教授說明：先跑 --smoke）"
python jepa_pipeline_utils.py --selftest | tail -n 1
python failure_diagnostics.py --selftest | tail -n 1
python jepa_expert_pipeline.py --smoke --out runs/smoke --device $DEV > runs_smoke.log 2>&1 || { echo "✗ smoke 失敗，見 runs_smoke.log"; tail -n 20 runs_smoke.log; exit 1; }
grep -a "done in" runs_smoke.log

echo "改動的設定：${SET:-（無，全部用教授的預設值）}"

step "1. 資料"
[ -f busi_jepa.npz ] || python prep_busi_jepa.py "$BUSI" busi_jepa.npz || exit 1

for r in full nojepa nosyn nojepa_nosyn; do
  step "2. $r"
  if [ -f runs/$r/report.json ]; then echo "已完成，略過"; continue; fi
  o=""
  case $r in nojepa) o="--no-jepa" ;; nosyn) o="--no-synthetic" ;; nojepa_nosyn) o="--no-jepa --no-synthetic" ;; esac
  python jepa_expert_pipeline.py --data busi_jepa.npz --out runs/$r --device $DEV $o ${SET:+--set $SET} > runs_$r.log 2>&1 \
    || { echo "✗ $r 失敗，見 runs_$r.log"; tail -n 20 runs_$r.log; exit 1; }
  grep -a "anchor Dice\|OOF failures\|kept\|certificate\|done in" runs_$r.log
  if [ -f runs/$r/coverage.npz ]; then
    python failure_diagnostics.py --coverage --npz runs/$r/coverage.npz --out-dir runs/$r/cov > runs/$r/cov.txt 2>&1 || echo "✗ $r coverage 失敗，見 runs/$r/cov.txt"
  fi
done

step "3. 彙整"
python - <<'PY'
import json, os
import pandas as pd
rows = []
for r in ('full', 'nojepa', 'nosyn', 'nojepa_nosyn'):
    f = f'runs/{r}/report.json'
    if not os.path.exists(f):
        continue
    R = json.load(open(f))
    T, C = R.get('test', {}), R.get('routing', {})
    a = R.get('flag_auroc', {}).get(R.get('flag_used'), {})
    cv = json.load(open(f'runs/{r}/cov/summary.json')) if os.path.exists(f'runs/{r}/cov/summary.json') else {}
    w = cv.get('w1', {})
    rows.append(dict(run=r, jepa=R['cfg']['use_jepa'], synthetic=R['cfg']['use_synthetic'],
                     anchor_test=T.get('anchor'), expert_test=T.get('expert_everywhere'), routed_test=T.get('routed'),
                     flagged=T.get('flagged_fraction'), n_test_failures=T.get('n_anchor_failures'),
                     anchor_on_failures=T.get('anchor_on_anchor_failures'), routed_on_failures=T.get('routed_on_anchor_failures'),
                     oof_failures=R.get('oof', {}).get('n_failures'), syn_kept=R.get('synthetic', {}).get('kept', 0),
                     flag=R.get('flag_used'), flag_auroc_D2=a.get('D2'),
                     gain_hat=C.get('gain_hat'), lower_bound=C.get('lower_bound'), certified=C.get('certified'),
                     covered=cv.get('covered_fraction'), covered_lb=cv.get('covered_fraction_lower_bound'),
                     W1=w.get('W1_real_syn'), W1_floor=w.get('W1_noise_floor_mean')))
S = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(S.round(4).T.to_string(header=False) if len(S) else '沒有結果')
S.to_csv('jepa_BUSI.csv', index=False, float_format='%.4f')
print('→ jepa_BUSI.csv')
PY
step "全部完成"
