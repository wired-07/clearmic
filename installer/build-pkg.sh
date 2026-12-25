#!/bin/sh
set -eu

if [ "$#" -ne 5 ]; then
    echo "Usage: $0 <app_path> <driver_path> <version> <arch> <output_pkg_path>" >&2
    exit 1
fi

APP_PATH="$1"
DRIVER_PATH="$2"
VERSION="$3"
ARCH="$4"
OUT_PKG="$5"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

echo "[build-pkg] Ad-hoc signing ClearMic.app and ClearMic.driver..."
codesign --force --deep --sign - --timestamp=none "$APP_PATH"
codesign --force --deep --sign - --timestamp=none "$DRIVER_PATH"
codesign --verify --deep --strict "$APP_PATH"
codesign --verify --deep --strict "$DRIVER_PATH"

# Stage app payload and disable bundle relocation so upgrades always land in /Applications.
mkdir -p "$WORK_DIR/app-root"
cp -R "$APP_PATH" "$WORK_DIR/app-root/ClearMic.app"

pkgbuild --analyze --root "$WORK_DIR/app-root" "$WORK_DIR/app-components.plist"
/usr/libexec/PlistBuddy -c "Set :0:BundleIsRelocatable false" "$WORK_DIR/app-components.plist" 2>/dev/null \
    || /usr/libexec/PlistBuddy -c "Add :0:BundleIsRelocatable bool false" "$WORK_DIR/app-components.plist"

pkgbuild \
    --root "$WORK_DIR/app-root" \
    --component-plist "$WORK_DIR/app-components.plist" \
    --identifier "com.clearmic.app.pkg" \
    --version "$VERSION" \
    --install-location "/Applications" \
    "$WORK_DIR/clearmic-app.pkg"

# Stage CoreAudio HAL driver payload with preinstall/postinstall scripts.
mkdir -p "$WORK_DIR/driver-root" "$WORK_DIR/scripts"
cp -R "$DRIVER_PATH" "$WORK_DIR/driver-root/ClearMic.driver"
cp "$SCRIPT_DIR/scripts/preinstall" "$WORK_DIR/scripts/preinstall"
cp "$SCRIPT_DIR/scripts/postinstall" "$WORK_DIR/scripts/postinstall"
chmod 755 "$WORK_DIR/scripts/preinstall" "$WORK_DIR/scripts/postinstall"

pkgbuild \
    --root "$WORK_DIR/driver-root" \
    --scripts "$WORK_DIR/scripts" \
    --identifier "com.clearmic.driver.pkg" \
    --version "$VERSION" \
    --install-location "/Library/Audio/Plug-Ins/HAL" \
    "$WORK_DIR/clearmic-driver.pkg"

# Build combined product installer.
sed \
    -e "s/@VERSION@/$VERSION/g" \
    -e "s/@HOST_ARCHS@/$ARCH/g" \
    "$SCRIPT_DIR/Distribution.xml" > "$WORK_DIR/Distribution.xml"

mkdir -p "$(dirname "$OUT_PKG")"
productbuild \
    --distribution "$WORK_DIR/Distribution.xml" \
    --resources "$SCRIPT_DIR" \
    --package-path "$WORK_DIR" \
    "$OUT_PKG"

# Verify installer payload structure.
VERIFY_DIR="$WORK_DIR/verify"
pkgutil --expand-full "$OUT_PKG" "$VERIFY_DIR"
test -d "$VERIFY_DIR/clearmic-app.pkg/Payload/ClearMic.app"
test -d "$VERIFY_DIR/clearmic-driver.pkg/Payload/ClearMic.driver"

echo "[build-pkg] Successfully built & verified: $OUT_PKG"
ls -lh "$OUT_PKG"
