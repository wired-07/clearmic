#!/bin/bash
set -euo pipefail

REPO_URL="https://github.com/wired-07/clearmic.git"
VERSION="0.2.0"

finish() {
  local code=$?
  echo ""
  if [ "$code" -ne 0 ]; then
    echo "=========================================="
    echo "  Build failed (exit code $code)."
    echo "  Scroll up and send a screenshot of the"
    echo "  error above so we can fix it!"
    echo "=========================================="
  fi
  read -r -p "Press Enter to close this window..." _
}
trap finish EXIT

echo "=========================================="
echo "   ClearMic — One-Click Mac Builder"
echo "=========================================="
echo ""

# 1. Detect CPU architecture (Apple Silicon vs Intel)
ARCH="$(uname -m)"
if [ "$ARCH" = "arm64" ]; then
  RUST_TARGET="aarch64-apple-darwin"
else
  ARCH="x86_64"
  RUST_TARGET="x86_64-apple-darwin"
fi
echo "[1/6] Detected Mac architecture: $ARCH ($RUST_TARGET)"

# 2. Ensure Xcode Command Line Tools are installed (provides clang, make, codesign, git)
if ! xcode-select -p >/dev/null 2>&1; then
  echo "[2/6] Installing Xcode Command Line Tools..."
  xcode-select --install 2>/dev/null || true
  echo ""
  echo ">>> A popup should appear asking to install Command Line Tools."
  echo ">>> Click 'Install', wait for it to finish, then press Enter here."
  read -r -p "Press Enter once Xcode Command Line Tools finish installing..." _
  if ! xcode-select -p >/dev/null 2>&1; then
    echo "ERROR: Xcode Command Line Tools still not detected."
    exit 1
  fi
else
  echo "[2/6] Xcode Command Line Tools: OK"
fi

# 3. Ensure Homebrew + Node.js are installed
if [ -x /opt/homebrew/bin/brew ]; then
  eval "$(/opt/homebrew/bin/brew shellenv)"
elif [ -x /usr/local/bin/brew ]; then
  eval "$(/usr/local/bin/brew shellenv)"
fi

if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  if ! command -v brew >/dev/null 2>&1; then
    echo "[3/6] Installing Homebrew (may ask for your Mac password)..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    if [ -x /opt/homebrew/bin/brew ]; then
      eval "$(/opt/homebrew/bin/brew shellenv)"
    elif [ -x /usr/local/bin/brew ]; then
      eval "$(/usr/local/bin/brew shellenv)"
    fi
  fi
  echo "[3/6] Installing Node.js..."
  brew install node
else
  echo "[3/6] Node.js: OK ($(node -v))"
fi

# 4. Ensure Rust + target are installed
if [ -f "$HOME/.cargo/env" ]; then
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi

if ! command -v cargo >/dev/null 2>&1 || ! command -v rustup >/dev/null 2>&1; then
  echo "[4/6] Installing Rust toolchain..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
else
  echo "[4/6] Rust: OK ($(rustc --version))"
fi
rustup target add "$RUST_TARGET"

# 5. Clone repo and build driver + app
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/clearmic-build.XXXXXX")"
echo "[5/6] Cloning ClearMic and building (takes ~3-6 minutes first time)..."
git clone --depth 1 "$REPO_URL" "$WORK_DIR/clearmic"
cd "$WORK_DIR/clearmic"

chmod +x \
  installer/build-pkg.sh \
  installer/scripts/preinstall \
  installer/scripts/postinstall \
  "installer/Uninstall ClearMic.command"

npm ci
make -C drivers/ClearMic clean all ARCHS="$ARCH"
npm run tauri build -- --target "$RUST_TARGET" --bundles app

# 6. Package .pkg onto Desktop and launch it
APP_PATH="target/${RUST_TARGET}/release/bundle/macos/ClearMic.app"
if [ ! -d "$APP_PATH" ]; then
  APP_PATH="src-tauri/target/${RUST_TARGET}/release/bundle/macos/ClearMic.app"
fi

VERSION="$(node -p "require('./package.json').version")"
OUT_PKG="$HOME/Desktop/ClearMic-${VERSION}-${ARCH}.pkg"
echo "[6/6] Packaging installer: $OUT_PKG"
./installer/build-pkg.sh \
  "$APP_PATH" \
  "drivers/ClearMic/build/ClearMic.driver" \
  "$VERSION" \
  "$ARCH" \
  "$OUT_PKG"

# Clean up temporary build folder (keeps Desktop clean!)
cd "$HOME"
rm -rf "$WORK_DIR"

echo ""
echo "=========================================="
echo "  SUCCESS! Saved to Desktop:"
echo "  $OUT_PKG"
echo "=========================================="
open -R "$OUT_PKG"
open "$OUT_PKG"
