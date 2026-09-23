#!/bin/sh
set -eu

asset_dir=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
work_dir=$(mktemp -d "${TMPDIR:-/tmp}/my-llm-icon.XXXXXX")
trap 'rm -rf "$work_dir"' EXIT HUP INT TERM

svg="$asset_dir/app-icon.svg"
png="$asset_dir/app-icon.png"
iconset="$work_dir/app-icon.iconset"

# The small native renderer supports the SVG primitives used by this icon and
# writes directly to a transparent RGBA bitmap. sips then creates icon sizes.
xcrun clang -fobjc-arc -fno-modules -framework AppKit \
  "$asset_dir/render-icon.m" -o "$work_dir/render-icon"
"$work_dir/render-icon" "$svg" "$png"
mkdir "$iconset"

render() {
  size=$1
  output=$2
  sips -z "$size" "$size" "$png" --out "$iconset/$output" >/dev/null
}

render 16 icon_16x16.png
render 32 icon_16x16@2x.png
cp "$iconset/icon_16x16@2x.png" "$iconset/icon_32x32.png"
render 64 icon_32x32@2x.png
render 128 icon_128x128.png
render 256 icon_128x128@2x.png
cp "$iconset/icon_128x128@2x.png" "$iconset/icon_256x256.png"
render 512 icon_256x256@2x.png
cp "$iconset/icon_256x256@2x.png" "$iconset/icon_512x512.png"
cp "$png" "$iconset/icon_512x512@2x.png"

iconutil -c icns "$iconset" -o "$asset_dir/app-icon.icns"
