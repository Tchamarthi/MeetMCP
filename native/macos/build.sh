#!/bin/sh
# Builds the macOS system-audio helper into the Python package.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
out="$here/../../src/meetmcp/bin"
mkdir -p "$out"
swiftc -O \
  -target "$(uname -m)-apple-macos14.2" \
  -o "$out/meetmcp-systemaudio" \
  "$here/SystemAudioTap.swift"
echo "built $out/meetmcp-systemaudio"
