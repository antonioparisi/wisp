#!/bin/zsh
# tauri-build.sh — `tauri build` with a stable code-signing identity when one
# is available, so macOS keeps Accessibility/Microphone grants across builds.
#
# Identity, in order of preference:
#   1. $APPLE_SIGNING_IDENTITY (e.g. a Developer ID)
#   2. A local "Wisp Self-Signed" certificate (see RELEASING.md)
#   3. Ad-hoc ("-", from tauri.conf.json) — grants reset on every build

set -euo pipefail
cd "$(dirname "$0")/.."

# Pass the certificate's SHA-1 fingerprint, not its name: signing by name
# can resolve to a different (even expired) certificate in the keychain.
SELF_SIGNED="Wisp Self-Signed"
if [[ -z "${APPLE_SIGNING_IDENTITY:-}" ]]; then
  FINGERPRINT=$(security find-identity -p codesigning 2>/dev/null \
    | grep -F "\"$SELF_SIGNED\"" | awk '{ print $2; exit }')
  [[ -n "$FINGERPRINT" ]] && export APPLE_SIGNING_IDENTITY="$FINGERPRINT"
fi
echo "Signing identity: ${APPLE_SIGNING_IDENTITY:-ad-hoc}"

export DYLD_LIBRARY_PATH="/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib/swift-5.5/macosx:${DYLD_LIBRARY_PATH:-}"
exec npx tauri build "$@"
