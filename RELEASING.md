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

# Analytics key (one-time): release builds refuse to start without it
cp .env.example .env   # then set VITE_POSTHOG_KEY to the PostHog project key
```

## The Gatekeeper problem

macOS **Gatekeeper** blocks apps that aren't properly signed by an Apple Developer. When users download your `.dmg` from GitHub, they see:

> **"Wisp can't be opened because it is from an unidentified developer"**

This happens because builds are **ad-hoc signed** by default (`signingIdentity: "-"` in `tauri.conf.json`) — fine for local testing, but macOS quarantines downloaded ad-hoc signed apps.

### Can I fix this without a paid Apple Developer account?

**No.** Apple intentionally requires a paid Developer ID certificate + notarization to distribute apps without Gatekeeper warnings. There is no free workaround.

Your options are:

| Approach | Cost | Gatekeeper warning? | Best for |
|----------|------|---------------------|----------|
| **Ad-hoc signing** (default) | Free | ⚠️ Yes — users must right-click → Open, or run `xattr` command | Personal use, friends, open-source community |
| **Developer ID + notarize** | $99/year Apple Developer | ✅ No warning — opens normally | Public distribution, paid product |
| **Build from source** | Free | ✅ No warning (no quarantine flag) | Power users, developers |

### Option A: Ad-hoc signing — what to tell users

Add this to your GitHub release notes:

```
## macOS Gatekeeper

Wisp is self-signed. On first open, macOS will show a security warning.

**Easy fix:** Right-click the Wisp app → **Open** → click **Open** in the dialog.

**Or run in Terminal:**
```bash
xattr -d com.apple.quarantine /Applications/Wisp.app
```
```

### Option B: Developer ID + notarize — no warning at all

This removes the warning completely. Users double-click the `.dmg` and it just works.

**Requirements:**
- Apple Developer account ($99/year)
- Developer ID Application certificate in your Keychain
- `notarytool` credentials stored

**One-time setup:**

1. **Get a Developer ID certificate**
   - Go to https://developer.apple.com/account/resources/certificates/list
   - Create "Developer ID Application" certificate
   - Download and double-click to add to Keychain

2. **Find your certificate name and Team ID**
   ```bash
   # Certificate name (e.g. "Developer ID Application: Antonio Parisi (ABCD123456)")
   security find-identity -v -p codesigning

   # Team ID (10 characters)
   # https://developer.apple.com/account#MembershipDetailsCard
   ```

3. **Store notarytool credentials**
   ```bash
   # Generate an app-specific password at https://appleid.apple.com
   xcrun notarytool store-credentials "wisp-notary" \
     --apple-id "your@email.com" \
     --team-id "ABCD123456" \
     --password "xxxx-xxxx-xxxx-xxxx"
   ```

4. **Tell the script which certificate to use** (optional if only one Developer ID Application certificate is installed)
   ```bash
   export WISP_SIGN_IDENTITY="Developer ID Application: Your Name (ABCD123456)"
   export WISP_NOTARY_PROFILE="wisp-notary"   # default
   ```
   Only **Developer ID Application** certificates can be notarized; "Apple Development" ones are rejected.

**Release with notarization:**

```bash
./scripts/release.sh --notarize
```

This signs the `.app` with your Developer ID (hardened runtime), notarizes and staples it, then rebuilds the `.dmg` from the stapled app and notarizes and staples that too. Users never see a warning.

## How to release

### One-command release (ad-hoc signed)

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

### One-command release (notarized — no Gatekeeper warning)

```bash
./scripts/release.sh --notarize
```

Same as above, but signs with your Apple Developer ID and notarizes.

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

# 2. Build (tauri:build runs `npm run build` for the frontend first)
npm run tauri:build

#    The app is ad-hoc signed during the build (local testing only).

# 3. Create release on GitHub
gh release create v0.1.1 \
  --title "Wisp v0.1.1" \
  src-tauri/target/release/bundle/dmg/*.dmg
```

For notarized distribution, run the signing script between steps 2 and 3:

```bash
./scripts/sign-and-notarize.sh
```

## Signing without a Developer ID (self-signed)

Ad-hoc builds get a new code identity on every build, so macOS forgets the
Accessibility grant each time. A free self-signed certificate fixes that
(Gatekeeper still shows the first-launch warning — only a Developer ID removes it):

1. Keychain Access → select the **login** keychain → menu **Keychain Access → Certificate Assistant → Create a Certificate…**
2. Name `Wisp Self-Signed`, Identity Type **Self Signed Root**, Certificate Type **Code Signing** → Create.

`npm run tauri:build` (via `scripts/tauri-build.sh`) signs with it automatically
when it's installed; otherwise it falls back to ad-hoc. Set
`APPLE_SIGNING_IDENTITY` to override. Keep the certificate (export it from
Keychain Access) — signing updates with a different certificate makes macOS
ask users for permissions again.

## The release asset

| File | Description |
|------|-------------|
| `Wisp_*.dmg` | macOS app bundle — Apple Silicon (M1 or newer) only |

## Troubleshooting

**Build fails with CMake/Swift errors**
→ Make sure Xcode is installed and `xcode-select -p` returns a valid path.

**`gh` not authenticated**
→ Run `gh auth login` and follow the prompts.

**Release already exists**
→ The script detects this and re-uploads the asset. Or delete the release on GitHub and retry.

**Want to just build without releasing?**
→ `npm run tauri:build` gives you the `.dmg` in `src-tauri/target/release/bundle/dmg/`.

**Notarization fails with "Invalid credentials"**
→ Re-run `xcrun notarytool store-credentials` with the correct app-specific password.

**Notarization fails with "The executable does not have the hardened runtime enabled"**
→ Make sure `src-tauri/entitlements.plist` exists and the signing script uses `--options runtime`.

**Notarized build records no audio**
→ The hardened runtime blocks the microphone unless `com.apple.security.device.audio-input` is in `src-tauri/entitlements.plist`.

**macOS keeps asking for Accessibility after every build**
→ Expected for ad-hoc builds: each build is a new code identity. Developer ID–signed builds keep the permission across updates.
