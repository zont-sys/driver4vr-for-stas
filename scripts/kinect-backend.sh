#!/usr/bin/env bash
set -euo pipefail

# Kinect v1 has two mutually exclusive Linux access paths:
#   - gspca_kinect -> /dev/video2 (V4L2)
#   - libfreenect -> direct libusb access
# Do not let the kernel camera driver claim the device while testing
# libfreenect. This script changes only a modprobe blacklist file.

action="${1:-status}"
blacklist_file="/etc/modprobe.d/kinect-v4l2.conf"

case "$action" in
  libfreenect)
    printf '%s\n' 'blacklist gspca_kinect' | sudo tee "$blacklist_file" >/dev/null
    if ! sudo modprobe -r gspca_kinect; then
      echo 'Не удалось выгрузить gspca_kinect. Проверь программы, использующие Kinect.' >&2
      echo 'Команда для диагностики: sudo fuser -v /dev/video*' >&2
      exit 1
    fi
    sudo udevadm control --reload-rules
    if lsmod | grep -q '^gspca_kinect'; then
      echo 'gspca_kinect всё ещё загружен; libfreenect запускать нельзя.' >&2
      exit 1
    fi
    echo 'V4L2 Kinect driver disabled for this boot. Now run: sudo freenect-glview'
    ;;
  v4l2|v4l2-color|v4l2-depth)
    sudo rm -f "$blacklist_file"
    sudo udevadm control --reload-rules
    sudo modprobe -r gspca_kinect 2>/dev/null || true
    if [[ "$action" == "v4l2-depth" ]]; then
      sudo modprobe gspca_kinect depth_mode=1
      echo 'V4L2 Kinect depth mode enabled.'
    else
      sudo modprobe gspca_kinect depth_mode=0
      echo 'V4L2 Kinect color/IR mode enabled.'
    fi
    v4l2-ctl --all -d /dev/video2 | sed -n '1,35p'
    ;;
  status)
    echo 'Loaded Kinect-related modules:'
    lsmod | grep -E 'gspca_kinect|snd_usb_audio' || true
    echo 'V4L2 nodes:'
    ls -l /dev/video* 2>/dev/null || true
    echo 'USB devices:'
    lsusb | grep -i -E '045e:02(a[d|e]|c2)' || true
    ;;
  *)
    echo "usage: $0 {libfreenect|v4l2-color|v4l2-depth|status}" >&2
    exit 2
    ;;
esac
