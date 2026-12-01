#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 scripts/validate_submission.py "${1:-ros2_ws/src/hanyang_autonomy}"
if [[ "${2:-}" == --build ]]; then
  bash scripts/build.sh
fi
