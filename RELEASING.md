# Releasing Wisp

Wisp is built and released **entirely on your Mac**. No GitHub Actions, no cloud build minutes, no costs.

## Why local?

Wisp compiles two large C++ libraries (Whisper.cpp + llama.cpp) from source. Each build takes 10–20 minutes and would consume 150–200 GitHub Actions billed minutes (macOS is 10×). On the free GitHub plan, that's unsustainable. Building locally on your Apple Silicon Mac reuses your dev environment and costs nothing.

## Prerequisites

```bash
# Make sure you have these installed:
npm --version          # Node.js
cargo --version        # Rust
gh --version           # GitHub CLI

# Authenticate GitHub CLI (one-time)
gh auth login
```

## How to release

### One-command release

```bash
cd /path/to/wisp
./scripts/release.sh
```

This script does everything:

1. **Bumps** patch version in `package.json`, `Cargo.toml`, `tauri.conf.json`
2. **Commits** the version bump
3. **Tags** the commit (`v0.1.2`)
4. **Builds** the frontend + Rust release binary
5. **Signs** the `.app` and `.dmg` with ad-hoc signature
6. **Asks** if you want to publish to GitHub Releases
7. **Uploads** the `.dmg` to the release page

### Bump options

```bash
./scripts/release.sh         # patch bump (0.1.0 → 0.1.1)
./scripts/release.sh minor   # minor bump (0.1.1 → 0.2.0)
./scripts/release.sh major   # major bump (0.2.0 → 1.0.0)
```

### Re-release existing tag

If a build failed and you want to retry without bumping:

```bash
./scripts/release.sh --skip-bump
```

This uses the most recent existing tag.

## What happens step by step

```
$ ./scripts/release.sh
Bumping version: 0.1.0 → 0.1.1
Committed and tagged v0.1.1
Building frontend...
Building release binary (this takes ~10–20 minutes)...
Signing app...
Signing DMG...
Build complete: src-tauri/target/release/bundle/dmg/Wisp_0.1.1_aarch64.dmg
Create GitHub release v0.1.1? [y/N] y
Creating release v0.1.1...
✓ Release v0.1.1 published!
  URL: https://github.com/antonioparisi/wisp/releases/tag/v0.1.1
```

## Manual steps (if you prefer)

If you don't want the script, do it manually:

```bash
# 1. Bump version
./scripts/bump-version.sh patch   # commits + tags

# 2. Build
npm run build
npm run tauri:build

# 3. Sign
codesign --force --deep --sign - src-tauri/target/release/bundle/macos/Wisp.app

# 4. Create release on GitHub
gh release create v0.1.1 \
  --title "Wisp v0.1.1" \
  src-tauri/target/release/bundle/dmg/*.dmg
```

## The release asset

| File | Description |
|------|-------------|
| `Wisp_*.dmg` | macOS app bundle — works on Apple Silicon (M1/M2/M3) and Intel |

Note: We're building for Apple Silicon only right now since that's your dev machine. If you need a universal binary (Apple Silicon + Intel), let me know and we'll add cross-compilation steps.

## Troubleshooting

**Build fails with CMake/Swift errors**
→ Make sure Xcode is installed and `xcode-select -p` returns a valid path.

**`gh` not authenticated**
→ Run `gh auth login` and follow the prompts.

**Release already exists**
→ The script detects this and re-uploads the asset. Or delete the release on GitHub and retry.

**Want to just build without releasing?**
→ `npm run tauri:build` gives you the `.dmg` in `src-tauri/target/release/bundle/dmg/`.
