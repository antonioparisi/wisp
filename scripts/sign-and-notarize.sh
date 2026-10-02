#!/bin/zsh
# sign-and-notarize.sh — Sign Wisp with Apple Developer ID and submit for notarization.
#
# This removes the "Wisp can't be opened because it is from an unidentified developer"
# Gatekeeper warning that users see with ad-hoc signed builds.
#
# Prerequisites:
#   1. Apple Developer account ($99/year): https://developer.apple.com
#   2. Developer ID Application certificate installed in your Keychain:
#      - In Xcode: Settings → Accounts → Manage Certificates → +
#      - Or: https://developer.apple.com/account/resources/certificates/list
#   3. App-specific password for notarytool:
#      xcrun notarytool store-credentials "AC_PASSWORD" \
#        --apple-id "your@email.com" \
#        --team-id "TEAMID123456" \
#        --password "app-specific-password"
#
# Usage:
#   ./scripts/sign-and-notarize.sh
#
#   Or with the release script:
#   ./scripts/release.sh --notarize

set -e

# ── Configuration (EDIT THESE) ────────────────────────────────────────────────

# Your Developer ID certificate name. Find it with:
#   security find-identity -v -p codesigning
DEV_ID="Apple Development: ant.parisi@gmail.com (QQS65Z9HLX)"

# Your Apple Team ID (10 characters). Find it at:
#   https://developer.apple.com/account#MembershipDetailsCard
TEAM_ID="TEAMID123456"

# Notary tool keychain profile name (from store-credentials above)
NOTARY_PROFILE="AC_PASSWORD"

# ── Auto-detect paths ─────────────────────────────────────────────────────────

APP_PATH="src-tauri/target/release/bundle/macos/Wisp.app"
DMG_PATH=$(ls src-tauri/target/release/bundle/dmg/*.dmg 2>/dev/null | head -1)
ZIP_PATH="src-tauri/target/release/bundle/macos/Wisp-notarize.zip"

if [[ ! -d "$APP_PATH" ]]; then
    echo "ERROR: $APP_PATH not found. Build first with: npm run tauri:build"
    exit 1
fi

if [[ "$DEV_ID" == "Developer ID Application: Your Name (TEAM_ID)" ]]; then
    echo "ERROR: You need to edit DEV_ID in this script first."
    echo ""
    echo "Find your certificate name with:"
    echo "  security find-identity -v -p codesigning"
    echo ""
    echo "Then edit scripts/sign-and-notarize.sh and set DEV_ID and TEAM_ID."
    exit 1
fi

echo "Signing .app with Developer ID: $DEV_ID..."
codesign --force --deep --sign "$DEV_ID" \
    --options runtime \
    --entitlements src-tauri/entitlements.plist \
    "$APP_PATH"

echo "Verifying signature..."
codesign --verify --deep --strict "$APP_PATH"
spctl -a -vv "$APP_PATH" || true

echo "Creating zip for notarization..."
ditto -c -k --sequesterRsrc --keepParent "$APP_PATH" "$ZIP_PATH"

echo "Submitting to Apple Notary Service..."
xcrun notarytool submit "$ZIP_PATH" \
    --keychain-profile "$NOTARY_PROFILE" \
    --team-id "$TEAM_ID" \
    --wait

echo "Stapling ticket to app..."
xcrun stapler staple "$APP_PATH"

# Also staple the DMG if it exists
if [[ -f "$DMG_PATH" ]]; then
    echo "Stapling ticket to DMG..."
    xcrun stapler staple "$DMG_PATH"
    echo ""
    echo "✅ Done. Both app and DMG are signed, notarized, and stapled."
    echo "   DMG: $DMG_PATH"
else
    echo ""
    echo "✅ Done. App is signed, notarized, and stapled."
    echo "   (DMG not found — run 'npm run tauri:build' to create one)"
fi

rm -f "$ZIP_PATH"
