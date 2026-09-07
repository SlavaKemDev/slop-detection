#!/usr/bin/env bash
set -euo pipefail

python -m aic.launch --config configs/moe_v6.yaml --stage calibrate
