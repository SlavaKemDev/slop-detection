#!/usr/bin/env bash
set -euo pipefail

python -m aic.moe_flops --json "$@"
