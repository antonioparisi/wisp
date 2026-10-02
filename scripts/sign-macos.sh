#!/bin/zsh
# sign-macos.sh — Self-sign the Wisp macOS app for local testing.
# For distribution, replace "-" with your Apple Developer ID.

set -e

APP_PATH="src-tauri/target/release/bundle/macos/Wisp.app"

if [[ ! -d "$APP_PATH" ]]; then
    echo "ERROR: $APP_PATH not found. Build first with: npm run tauri:build"
    exit 1
fi

echo "Signing Wisp.app..."
codesign --force --deep --sign - \
    --entitlements src-tauri/entitlements.plist \
    "$APP_PATH"

echo "Verifying signature..."
codesign --verify --deep --strict "$APP_PATH"

echo "Done. App is self-signed."
