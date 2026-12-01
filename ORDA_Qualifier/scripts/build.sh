#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
docker compose build ros
docker compose run --rm --no-deps participant bash -lc '
 source /opt/ros/jazzy/setup.bash
 source /opt/orda_ws/install/setup.bash
 mkdir -p /workspace/participant_ws/src
 cp -R /submission/hanyang_autonomy /workspace/participant_ws/src/hanyang_autonomy
 cd /workspace/participant_ws
 colcon build --packages-select hanyang_autonomy
 source install/setup.bash
 ros2 pkg prefix hanyang_autonomy
 test -f install/hanyang_autonomy/share/hanyang_autonomy/launch/participant.launch.py
'
