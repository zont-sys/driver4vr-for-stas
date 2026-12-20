#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_dir="$root/third_party/libfreenect"
build_dir="$root/build/libfreenect"

if [[ ! -f "$source_dir/CMakeLists.txt" ]]; then
  echo "libfreenect source is missing: $source_dir" >&2
  exit 1
fi
if ! command -v cmake >/dev/null 2>&1; then
  echo "cmake is required but is not installed" >&2
  echo "Arch/CachyOS: sudo pacman -S cmake" >&2
  exit 2
fi

cmake -S "$source_dir" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DBUILD_EXAMPLES=OFF \
  -DBUILD_FAKENECT=OFF \
  -DBUILD_CV=OFF \
  -DBUILD_PYTHON=OFF \
  -DBUILD_OPENNI2_DRIVER=OFF
cmake --build "$build_dir" --parallel

echo "Built libfreenect in $build_dir"
