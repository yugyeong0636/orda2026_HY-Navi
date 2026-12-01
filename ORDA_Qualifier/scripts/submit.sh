#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 scripts/validate_submission.py ros2_ws/src/hanyang_autonomy
python3 scripts/validate_submission.py ros2_ws/src/hanyang_autonomy --zip "${1:-Hanyang_submission.zip}"
