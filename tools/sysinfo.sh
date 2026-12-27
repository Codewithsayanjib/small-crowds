#!/bin/bash
# Records system state into data/raw/sysinfo_<ts>.txt
cd "$(dirname "$0")/.." || exit 1
mkdir -p data/raw
OUT="data/raw/sysinfo_$(date +%Y%m%d_%H%M%S).txt"
{ echo "== date"; date
  echo "== macOS"; sw_vers
  echo "== chip"; sysctl -n machdep.cpu.brand_string; system_profiler SPHardwareDataType | grep -E "Chip|Cores|Memory"
  echo "== RAM bytes"; sysctl -n hw.memsize
  echo "== battery"; pmset -g batt
  echo "== thermal"; pmset -g therm
  echo "== low power mode"; pmset -g | grep -i lowpowermode
  echo "== disk"; df -h . ; } > "$OUT" 2>&1
echo "$OUT"
