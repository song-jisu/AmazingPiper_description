#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
export OPENBLAS_NUM_THREADS=1 ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST QT_QPA_PLATFORM=xcb
unset ROS_LOCALHOST_ONLY
mkdir -p results/rviz
exec 9>"/tmp/amazingpiper-preview-$UID.lock"
flock -n 9 || { echo 'Close the existing preview first'; exit 1; }
if [[ "$1" != "--snapshot" ]]; then
    ssh -T -o BatchMode=yes Thor-jisu 'cd AmazingPiper_ws && .venv/bin/python -' <rviz_preview/capture.py >results/rviz/new.npz
    PYTHONPATH=. "$HOME/.cache/amazingpiper-sim/bin/python" rviz_preview/register.py
fi
exec /usr/bin/python3 -u rviz_preview/app.py "$@"
