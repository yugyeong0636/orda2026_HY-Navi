#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
mode="${1:-run}"
if [[ "$mode" == install ]]; then
  [[ "$EUID" == 0 ]] || { echo 'Installation needs root/sudo.' >&2; exit 1; }
  . /etc/os-release
  [[ "$ID" == ubuntu && "$VERSION_ID" == 24.04 ]] || { echo 'Ubuntu 24.04 is required.' >&2; exit 1; }
  export DEBIAN_FRONTEND=noninteractive
  apt-get update
  apt-get install -y locales curl ca-certificates software-properties-common git
  locale-gen en_US.UTF-8
  add-apt-repository -y universe
  # Official ROS repository bootstrap package includes the repository and signing key.
  bootstrap="$(mktemp -d)"
  trap 'rm -f "$bootstrap/ros2-apt-source.deb"; rmdir "$bootstrap"' EXIT
  curl --fail --location --retry 3 'https://github.com/ros-infrastructure/ros-apt-source/releases/download/1.1.0/ros2-apt-source_1.1.0.noble_all.deb' -o "$bootstrap/ros2-apt-source.deb"
  printf '%s  %s\n' '35441f3092fd05773a3c397fab38661bec466584c7a1f1c05366579997cb5fe7' "$bootstrap/ros2-apt-source.deb" | sha256sum --check -
  dpkg -i "$bootstrap/ros2-apt-source.deb"
  apt-get update
  apt-get install -y ros-jazzy-ros-base ros-jazzy-cv-bridge ros-jazzy-rqt-image-view python3-colcon-common-extensions python3-numpy python3-opencv build-essential
  endpoint=/opt/hanyang-qualifier/ros_tcp_endpoint
  if [[ ! -d "$endpoint" ]]; then
    mkdir -p /opt/hanyang-qualifier
    git clone --depth 1 --branch ROS2v0.7.0 https://github.com/Unity-Technologies/ROS-TCP-Endpoint.git "$endpoint"
  fi
  [[ "$(git -C "$endpoint" describe --tags --exact-match)" == ROS2v0.7.0 ]] || { echo 'Unexpected endpoint version.' >&2; exit 1; }
  exit 0
fi
[[ -f /opt/ros/jazzy/setup.bash ]] || { echo 'ROS2 Jazzy missing. Run installation first.' >&2; exit 1; }
[[ "$EUID" != 0 ]] || { echo 'Run development as a normal user, not root.' >&2; exit 1; }
export LANG=en_US.UTF-8 ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_fastrtps_cpp PYTHONDONTWRITEBYTECODE=1
# Docker-only peers must not override native single-machine discovery.
unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
set +u
source /opt/ros/jazzy/setup.bash
set -u
exec python3 "$root/scripts/native_session.py" "$mode"
