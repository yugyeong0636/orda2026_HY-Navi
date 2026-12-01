#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
player_args=(--quality-high)
case "${1:-practice}" in
  practice|--practice) ;;
  --evaluation) player_args+=(--evaluation) ;;
  *) echo 'Usage: bash scripts/run.sh [--practice|--evaluation]' >&2; exit 1 ;;
esac
python3 scripts/validate_submission.py ros2_ws/src/hanyang_autonomy
docker image inspect orda-qualifier:1.0.0 >/dev/null
docker compose up -d --force-recreate --wait --wait-timeout 30 ros
docker compose up -d --force-recreate participant
player_pid=""
logs_pid=""
cleanup() {
  if [[ -n "$player_pid" ]]; then kill "$player_pid" 2>/dev/null || true; fi
  if [[ -n "$logs_pid" ]]; then kill "$logs_pid" 2>/dev/null || true; fi
  docker compose stop participant ros
}
trap cleanup EXIT
trap 'exit 130' INT TERM
if [[ "$(uname -s)" == Darwin ]]; then
  executable=$(python3 -c 'import plistlib; print(plistlib.load(open("simulator/ORDA_Qualifier.app/Contents/Info.plist", "rb"))["CFBundleExecutable"])')
  simulator="simulator/ORDA_Qualifier.app/Contents/MacOS/$executable"
  [[ -x "$simulator" ]] || { echo "Build or install the macOS simulator first." >&2; exit 1; }
  "$simulator" "${player_args[@]}" --result-dir "$PWD/results" &
elif [[ -x simulator/ORDA_Qualifier.x86_64 ]]; then
  simulator/ORDA_Qualifier.x86_64 "${player_args[@]}" --result-dir "$PWD/results" &
elif [[ -f simulator/ORDA_Qualifier.exe ]]; then
  simulator/ORDA_Qualifier.exe "${player_args[@]}" --result-dir "$PWD/results" &
else
  echo "No supported simulator player was found." >&2
  exit 1
fi
player_pid=$!
docker compose logs -f participant &
logs_pid=$!
wait "$player_pid"
player_pid=""
