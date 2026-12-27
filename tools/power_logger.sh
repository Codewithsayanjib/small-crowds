#!/bin/bash
# Usage: sudo ./tools/power_logger.sh   (leave running during collection)
cd "$(dirname "$0")/.." || exit 1
mkdir -p data/power
OUT="data/power/power_$(date +%Y%m%d_%H%M%S).txt"
powermetrics --samplers cpu_power,gpu_power -i 200 >> "$OUT"
