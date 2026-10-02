#!/bin/zsh
# sign-and-notarize.sh — Sign Wisp with a Developer ID, notarize and staple
# both the app and the DMG, so users never see a Gatekeeper warning.
#
# Prerequisites:
#   1. Apple Developer Program membership: https://developer.apple.com
#   2. A "Developer ID Application" certificate in your Keychain
#      (Xcode → Settings → Accounts → Manage Certificates → + → Developer ID Application).
#      "Apple Development" certificates cannot be notarized.
#   3. A notarytool keychain profile:
#        xcrun notarytool store-credentials wisp-notary \
#          --apple-id "you@example.com" --team-id "TEAMID1234" --password "app-specific-password"
#
# Configuration (environment variables):
#   WISP_SIGN_IDENTITY   Certificate name, e.g. "Developer ID Application: Jane Doe (TEAMID1234)".
#                        Optional when exactly one Developer ID Application identity is installed.
#   WISP_NOTARY_PROFILE  notarytool keychain profile (default: wisp-notary)
#
# Usage:
#   ./scripts/sign-and-notarize.sh        # after `npm run tauri:build`
#   ./scripts/release.sh --notarize       # full release

set -euo pipefail
cd "$(dirname "$0")/.."

BUNDLE_DIR="src-tauri/target/release/bundle"
APP_PATH="$BUNDLE_DIR/macos/Wisp.app"
ENTITLEMENTS="src-tauri/entitlements.plist"
NOTARY_PROFILE="${WISP_NOTARY_PROFILE:-wisp-notary}"

function fail() { echo "ERROR: $1" >&2; exit 1; }

[[ -d "$APP_PATH" ]] || fail "$APP_PATH not found. Build first with: npm run tauri:build"

# ── Signing identity ─────────────────────────────────────────────────────────
IDENTITY="${WISP_SIGN_IDENTITY:-}"
if [[ -z "$IDENTITY" ]]; then
  IDENTITIES=("${(@f)$(security find-identity -v -p codesigning | sed -n 's/.*"\(Developer ID Application: .*\)"/\1/p')}")
  IDENTITIES=(${IDENTITIES:#})
  (( ${#IDENTITIES} == 1 )) || fail "Set WISP_SIGN_IDENTITY (found ${#IDENTITIES} Developer ID Application identities)."
  IDENTITY="${IDENTITIES[1]}"
fi
[[ "$IDENTITY" == "Developer ID Application:"* ]] \
  || fail "'$IDENTITY' is not a Developer ID Application certificate; Apple only notarizes those."

function notarize() {
  echo "Submitting $1 to the Apple notary service (this can take a few minutes)..."
  xcrun notarytool submit "$1" --keychain-profile "$NOTARY_PROFILE" --wait
}

# ── App: sign (hardened runtime) → notarize → staple ─────────────────────────
echo "Signing Wisp.app with: $IDENTITY"
codesign --force --deep --timestamp --options runtime \
  --entitlements "$ENTITLEMENTS" --sign "$IDENTITY" "$APP_PATH"
codesign --verify --deep --strict "$APP_PATH"

ZIP_PATH="$BUNDLE_DIR/macos/Wisp-notarize.zip"
ditto -c -k --keepParent "$APP_PATH" "$ZIP_PATH"
notarize "$ZIP_PATH"
rm -f "$ZIP_PATH"
xcrun stapler staple "$APP_PATH"

# ── DMG: rebuild from the stapled app → sign → notarize → staple ─────────────
# The DMG produced by `tauri build` contains the app as it was *before*
# signing, so it must be recreated.
# Overwrite the DMG tauri produced (release.sh uploads that path).
DMG_PATH=$(ls "$BUNDLE_DIR"/dmg/*.dmg 2>/dev/null | head -1)
[[ -n "$DMG_PATH" ]] || DMG_PATH="$BUNDLE_DIR/dmg/Wisp_$(node -p "require('./package.json').version")_aarch64.dmg"
STAGING=$(mktemp -d)
trap 'rm -rf "$STAGING"' EXIT
ditto "$APP_PATH" "$STAGING/Wisp.app"
ln -s /Applications "$STAGING/Applications"
mkdir -p "$(dirname "$DMG_PATH")"
rm -f "$DMG_PATH"
hdiutil create -volname "Wisp" -srcfolder "$STAGING" -ov -format UDZO "$DMG_PATH" >/dev/null

codesign --force --timestamp --sign "$IDENTITY" "$DMG_PATH"
notarize "$DMG_PATH"
xcrun stapler staple "$DMG_PATH"

spctl --assess --type open --context context:primary-signature -vv "$DMG_PATH"
echo ""
echo "✅ Signed, notarized and stapled: $DMG_PATH"
