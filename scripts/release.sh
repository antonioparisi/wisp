#!/bin/zsh
# release.sh — Build and release Wisp locally on your Mac.
#
# Usage:
#   ./scripts/release.sh              # Bump patch, build, create GitHub release
#   ./scripts/release.sh minor        # Bump minor version
#   ./scripts/release.sh major        # Bump major version
#   ./scripts/release.sh --skip-bump  # Don't bump version, just build & release current tag
#   ./scripts/release.sh --notarize   # Sign with Developer ID + notarize (no Gatekeeper warning)
#
# Prerequisites:
#   - npm, cargo, rustc installed
#   - GitHub CLI (gh) installed and authenticated: gh auth login
#   - Xcode command line tools
#   - For --notarize: Apple Developer ID certificate + notarytool credentials

set -e

BUMP_TYPE="patch"
SKIP_BUMP=false
NOTARIZE=false

for arg in "$@"; do
  case "$arg" in
    --skip-bump) SKIP_BUMP=true ;;
    --notarize)  NOTARIZE=true ;;
    major)       BUMP_TYPE="major" ;;
    minor)       BUMP_TYPE="minor" ;;
    patch)       BUMP_TYPE="patch" ;;
  esac
done

cd "$(dirname "$0")/.."

# ── Helpers ───────────────────────────────────────────────────────────────────

function green() { echo "\033[0;32m$1\033[0m"; }
function yellow() { echo "\033[0;33m$1\033[0m"; }
function red() { echo "\033[0;31m$1\033[0m"; }

function check_prereqs() {
  command -v npm >/dev/null 2>&1 || { red "npm not found. Install Node.js."; exit 1; }
  command -v cargo >/dev/null 2>&1 || { red "cargo not found. Install Rust."; exit 1; }
  command -v gh >/dev/null 2>&1 || { red "gh (GitHub CLI) not found. Install: brew install gh"; exit 1; }
  gh auth status >/dev/null 2>&1 || { red "gh not authenticated. Run: gh auth login"; exit 1; }
}

# ── Version bump ──────────────────────────────────────────────────────────────

if [[ "$SKIP_BUMP" == false ]]; then
  CURRENT=$(node -p "require('./package.json').version")
  MAJOR=$(echo "$CURRENT" | cut -d. -f1)
  MINOR=$(echo "$CURRENT" | cut -d. -f2)
  PATCH=$(echo "$CURRENT" | cut -d. -f3)

  if [[ "$BUMP_TYPE" == "major" ]]; then
    MAJOR=$((MAJOR + 1)); MINOR=0; PATCH=0
  elif [[ "$BUMP_TYPE" == "minor" ]]; then
    MINOR=$((MINOR + 1)); PATCH=0
  else
    PATCH=$((PATCH + 1))
  fi

  NEW="${MAJOR}.${MINOR}.${PATCH}"
  TAG="v${NEW}"

  yellow "Bumping version: $CURRENT → $NEW"

  # Update package.json
  node -e "
    const fs = require('fs');
    const pkg = JSON.parse(fs.readFileSync('./package.json', 'utf8'));
    pkg.version = '$NEW';
    fs.writeFileSync('./package.json', JSON.stringify(pkg, null, 2) + '\n');
  "

  # Update Cargo.toml
  python3 -c "
import re
with open('src-tauri/Cargo.toml', 'r') as f: c = f.read()
c = re.sub(r'^version = \"[^\"]+\"', 'version = \"$NEW\"', c, count=1)
with open('src-tauri/Cargo.toml', 'w') as f: f.write(c)
"

  # Update tauri.conf.json
  node -e "
    const fs = require('fs');
    const cfg = JSON.parse(fs.readFileSync('./src-tauri/tauri.conf.json', 'utf8'));
    cfg.version = '$NEW';
    fs.writeFileSync('./src-tauri/tauri.conf.json', JSON.stringify(cfg, null, 2) + '\n');
  "

  git add package.json src-tauri/Cargo.toml src-tauri/tauri.conf.json
  git commit -m "chore(release): $NEW"
  git tag -a "$TAG" -m "Release $TAG"

  green "Committed and tagged $TAG"
else
  TAG=$(git describe --tags --abbrev=0 2>/dev/null)
  if [[ -z "$TAG" ]]; then
    red "No existing tag found. Run without --skip-bump first."
    exit 1
  fi
  NEW="${TAG#v}"
  yellow "Using existing tag: $TAG (version $NEW)"
fi

# ── Build ─────────────────────────────────────────────────────────────────────

yellow "Building release binary (this takes ~10–20 minutes)..."
npm run tauri:build

# ── Sign ──────────────────────────────────────────────────────────────────────

APP_PATH="src-tauri/target/release/bundle/macos/Wisp.app"
DMG_PATH=$(ls src-tauri/target/release/bundle/dmg/*.dmg 2>/dev/null | head -1)

if [[ "$NOTARIZE" == true ]]; then
  if [[ -x "./scripts/sign-and-notarize.sh" ]]; then
    green "Notarizing with Apple Developer ID..."
    ./scripts/sign-and-notarize.sh
  else
    red "Notarization script not found or not executable: ./scripts/sign-and-notarize.sh"
    exit 1
  fi
else
  if [[ -d "$APP_PATH" ]]; then
    green "Self-signing app (ad-hoc)..."
    codesign --force --deep --sign - \
      --entitlements src-tauri/entitlements.plist \
      "$APP_PATH"
  fi

  if [[ -f "$DMG_PATH" ]]; then
    green "Self-signing DMG (ad-hoc)..."
    codesign --force --sign - "$DMG_PATH"
  fi

  yellow ""
  yellow "⚠️  Ad-hoc signed build. Users will see a Gatekeeper warning."
  yellow "   To distribute without warnings, run: ./scripts/release.sh --notarize"
fi

# ── Release ───────────────────────────────────────────────────────────────────

if [[ -f "$DMG_PATH" ]]; then
  green "Build complete: $DMG_PATH"

  read -q "REPLY?Create GitHub release $TAG? [y/N] "
  echo ""

  if [[ "$REPLY" == "y" ]]; then
    # Check if release already exists
    if gh release view "$TAG" >/dev/null 2>&1; then
      yellow "Release $TAG already exists. Uploading asset..."
      gh release upload "$TAG" "$DMG_PATH" --clobber
    else
      green "Creating release $TAG..."
      gh release create "$TAG" \
        --title "Wisp $TAG" \
        --notes "See [commit history]($(gh repo view --json url -q .url)/commits/main/) for changes." \
        "$DMG_PATH"
    fi

    green ""
    green "✓ Release $TAG published!"
    green "  URL: $(gh repo view --json url -q .url)/releases/tag/$TAG"
  else
    yellow "Skipping GitHub release."
    yellow "To create it manually: gh release create $TAG $DMG_PATH"
  fi
else
  red "DMG not found. Build may have failed."
  exit 1
fi

green ""
green "Done! 🎉"
