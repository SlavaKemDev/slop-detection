#!/usr/bin/env bash
# Execute only on the agreed GPU server, after committing/pushing this recipe.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a
source .env
set +a
export OMP_NUM_THREADS=4
export NO_ALBUMENTATIONS_UPDATE=1
export COMET_LOGGING_CONSOLE=off
export COMET_LOG_CODE=false
export COMET_LOG_ENV_DETAILS=false

data_dir=${FINAL_DATA_DIR:-/workspace/final-data}
run_dir=${FINAL_RUN_DIR:-/workspace/final-runs}
mkdir -p "$data_dir" "$run_dir"
python -c 'import os; assert os.getenv("COMET_API_KEY") and os.getenv("COMET_WORKSPACE"), "Missing COMET_API_KEY / COMET_WORKSPACE on server"'
if [[ ! -f "$data_dir/index.csv" ]]; then
  stage1_zip=/workspace/train_stage1.zip
  python scripts/download_train_archive.py --out "$stage1_zip"
  python -c 'from pathlib import Path; from scripts.prepare_stage2_hf import download; download("train_stage2.zip", Path("/workspace/train_stage2.zip"))'
  python scripts/prepare_final_data.py --out "$data_dir" --stage1 "$stage1_zip" \
    --stage2-archive /workspace/train_stage2.zip \
    --stage1-train-limit 12000 --stage1-val-limit 512 --download --allow-full-download --workers 16
fi

common=(--data "$data_dir" --index "$data_dir/index.csv" --prepared-index --native-val
        --encoder timm-efficientnet-b4 --decoder unet --size 768 --epochs 10
        --batch-size 8 --epoch-samples 12000 --num-workers 6 --channels-last
        --lr 0.0002 --ema-decay 0.99 --neg-fraction 0.3 --stage2-fraction 0.75
        --aug-preset base --comet-project aiijc26-slava-stage2-eda-moe)
python -m aic.train "${common[@]}" --out "$run_dir/b4-768-single" --num-experts 1 --comet-name b4-768-single
python -m aic.train "${common[@]}" --out "$run_dir/b4-768-moe" --num-experts 2 --comet-name b4-768-moe
python -m pip freeze > "$run_dir/environment.txt"
echo 'Training complete. Copy metrics, best/last checkpoints for the winning run, then destroy the instance.'
