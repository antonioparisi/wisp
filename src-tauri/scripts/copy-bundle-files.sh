#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
BUNDLE="$PROJECT_DIR/src-tauri/target/release/bundle/macos/Wisp.app"

echo "Bundle contents:"
ls -la "$BUNDLE/Contents/Frameworks/"
ls -la "$BUNDLE/Contents/MacOS/"
