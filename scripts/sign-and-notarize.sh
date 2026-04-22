#!/bin/zsh
# sign-and-notarize.sh — Sign with Apple Developer ID and submit for notarization.
# Prerequisites:
#   1. Apple Developer account
#   2. Developer ID Application certificate in Keychain
#   3. Notary tool credentials stored: xcrun notarytool store-credentials AC_PASSWORD

set -e

APP_PATH="src-tauri/target/release/bundle/macos/Wisp.app"
DMG_PATH="src-tauri/target/release/bundle/dmg/Wisp_0.1.0_aarch64.dmg"
ZIP_PATH="Wisp.zip"

if [[ ! -d "$APP_PATH" ]]; then
    echo "ERROR: $APP_PATH not found. Build first with: npm run tauri:build"
    exit 1
fi

# Replace with your actual Developer ID
DEV_ID="Developer ID Application: Your Name (TEAM_ID)"

echo "Signing with Developer ID..."
codesign --force --deep --sign "$DEV_ID" \
    --options runtime \
    --entitlements src-tauri/Info.plist \
    "$APP_PATH"

echo "Creating zip for notarization..."
ditto -c -k --sequesterRsrc --keepParent "$APP_PATH" "$ZIP_PATH"

echo "Submitting to Apple Notary Service..."
xcrun notarytool submit "$ZIP_PATH" --keychain-profile "AC_PASSWORD" --wait

echo "Stapling ticket to app..."
xcrun stapler staple "$APP_PATH"

# Also staple the DMG if it exists
if [[ -f "$DMG_PATH" ]]; then
    xcrun stapler staple "$DMG_PATH"
fi

rm -f "$ZIP_PATH"
echo "Done. App is signed, notarized, and stapled."
