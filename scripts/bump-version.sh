#!/bin/zsh
# bump-version.sh — Bump patch version in package.json and Cargo.toml, commit, and tag.
# Usage: ./scripts/bump-version.sh [major|minor|patch]
# Defaults to 'patch' if no argument given.

set -e

BUMP_TYPE="${1:-patch}"

cd "$(dirname "$0")/.."

# Read current version from package.json
CURRENT=$(node -p "require('./package.json').version")
echo "Current version: $CURRENT"

# Parse semver
MAJOR=$(echo "$CURRENT" | cut -d. -f1)
MINOR=$(echo "$CURRENT" | cut -d. -f2)
PATCH=$(echo "$CURRENT" | cut -d. -f3)

# Bump
if [[ "$BUMP_TYPE" == "major" ]]; then
  MAJOR=$((MAJOR + 1))
  MINOR=0
  PATCH=0
elif [[ "$BUMP_TYPE" == "minor" ]]; then
  MINOR=$((MINOR + 1))
  PATCH=0
else
  PATCH=$((PATCH + 1))
fi

NEW="${MAJOR}.${MINOR}.${PATCH}"
echo "New version: $NEW"

# Update package.json
node -e "
  const fs = require('fs');
  const pkg = JSON.parse(fs.readFileSync('./package.json', 'utf8'));
  pkg.version = '$NEW';
  fs.writeFileSync('./package.json', JSON.stringify(pkg, null, 2) + '\n');
"

# Update Cargo.toml
cat > /tmp/bump_cargo.py << 'PYEOF'
import sys, re
with open(sys.argv[1], 'r') as f:
    content = f.read()
content = re.sub(r'^version = "[^"]+"', 'version = "' + sys.argv[2] + '"', content, count=1, flags=re.M)
with open(sys.argv[1], 'w') as f:
    f.write(content)
PYEOF
python3 /tmp/bump_cargo.py src-tauri/Cargo.toml "$NEW"
rm -f /tmp/bump_cargo.py

# Update tauri.conf.json
python3 -c "
import json, sys
with open('src-tauri/tauri.conf.json', 'r') as f:
    data = json.load(f)
data['version'] = sys.argv[1]
with open('src-tauri/tauri.conf.json', 'w') as f:
    json.dump(data, f, indent=2)
    f.write('\n')
" "$NEW"

echo "Updated package.json, Cargo.toml, and tauri.conf.json"

# Commit and tag
git add package.json src-tauri/Cargo.toml src-tauri/tauri.conf.json
git commit -m "chore(release): v${NEW}"
git tag -a "v${NEW}" -m "Release v${NEW}"

echo ""
echo "Created commit and tag v${NEW}"
echo "To push: git push origin main --tags"
