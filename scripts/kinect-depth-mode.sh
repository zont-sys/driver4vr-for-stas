#!/usr/bin/env bash
set -euo pipefail

mode="${1:-depth}"
case "$mode" in
  depth|color) ;;
  *) echo "usage: $0 depth|color" >&2; exit 2 ;;
esac

echo "Close ffplay/other programs using the Kinect video device first."
sudo modprobe -r gspca_kinect
if [[ "$mode" == depth ]]; then
  sudo modprobe gspca_kinect depth_mode=1
else
  sudo modprobe gspca_kinect depth_mode=0
fi
v4l2-ctl --all -d /dev/video2 | sed -n '1,35p'
