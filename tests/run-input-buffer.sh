#!/usr/bin/env bash
# macOS, after npm ci: tests/run-input-buffer.sh /path/to/litert-1.4.0.aar
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
unzip -q "${1:?Pass the path to a LiteRT AAR}" 'headers/*' -d "$tmp"
cd "$(dirname "$0")/.."
rn=node_modules/react-native/ReactCommon
xcrun clang++ -std=c++20 -O2 -DNDEBUG -DANDROID -framework JavaScriptCore \
  -Icpp -I"$rn" -I"$rn/jsi" -I"$tmp/headers" -I"$tmp/headers/external/org_tensorflow" \
  "$rn/jsc/JSCRuntime.cpp" "$rn/jsi/jsi/jsi.cpp" cpp/jsi/TypedArray.cpp \
  cpp/TensorHelpers.cpp tests/input-buffer.cpp -o "$tmp/input-buffer"
"$tmp/input-buffer"
