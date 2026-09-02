#!/usr/bin/env bash
# Воспроизведение лучшего решения: MaxViT-T + UNet @512, val AIC 0.9045.
#
# Два этапа, потому что косинусное расписание доезжает до конца только в
# длинном прогоне, а на кластере задача ограничена по времени:
#   1) базовый прогон 12 эпох (реально успевает 10 из-за лимита 4 ч) -> 0.8834
#   2) дообучение с лучших весов, 19 эпох по новому расписанию      -> 0.9045
#
# Требования: распакованные шарды 576x576 (cluster/fetch_shards.py) и
# индекс meta/train_full.csv. Окружение — cluster/requirements-cluster.txt.
#
# Ключевые моменты, без которых не работает (подробности в FINDINGS.md):
#   * float16, а не bfloat16: на V100 (sm_70) bf16 эмулируется и backward
#     замедляется в 20 раз. Выбор типа зашит в aic/train.py по compute capability.
#   * одна карта на задачу: DataParallel здесь в 7 раз медленнее одной GPU.
#   * запуск через srun и поднятый ulimit -n: иначе падает поток pin_memory.

set -euo pipefail

W="${AIC_ROOT:-/scratch/ws/aaturevich-aic}"
PY="$W/venv/bin/python"
DATA="$W/data"
INDEX="$W/work/meta/train_full.csv"
ENC="tu-maxvit_tiny_tf_512.in1k"

cd "$W/work"
ulimit -n 65536 2>/dev/null || true

echo "=== этап 1: базовый прогон, 12 эпох ==="
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-4}" \
  "$PY" -m aic.train \
    --data "$DATA" --index "$INDEX" \
    --out "$W/runs/maxvit_base" \
    --encoder "$ENC" --decoder unet --size 512 \
    --epochs 12 --batch-size 12 --lr 2e-4 \
    --num-workers 4 --epoch-samples 50000 \
    --channels-last --preprocessed

echo "=== этап 2: дообучение с лучших весов, 19 эпох ==="
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-4}" \
  "$PY" -m aic.train \
    --data "$DATA" --index "$INDEX" \
    --out "$W/runs/maxvit_final" \
    --encoder "$ENC" --decoder unet --size 512 \
    --epochs 19 --batch-size 12 --lr 1e-4 \
    --num-workers 4 --epoch-samples 50000 \
    --channels-last --preprocessed \
    --init-from "$W/runs/maxvit_base/best.pth"

echo "=== инференс и сборка сабмита ==="
"$PY" -m aic.predict \
  --data "$DATA/test_stage1" \
  --test-csv "$DATA/test_stage1/test.csv" \
  --checkpoint "$W/runs/maxvit_final/best.pth" \
  --out "$W/submissions/final" --path-prefix "" \
  --batch-size 16 --num-workers 4 --zip

echo "готово: $W/submissions/final.zip"
