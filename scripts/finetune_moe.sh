#!/usr/bin/env bash
set -euo pipefail

python -m aic.launch --config configs/moe_v6_finetune.yaml --stage finetune
