#!/bin/sh
# Builds the release and lays out Sharpsight for Macs: dist/Sharpsight.app (the player, the
# libraries from scripts/build-mac-deps.sh in Contents/Frameworks, the licences in
# Contents/Resources), signed ad hoc (not with a Developer ID, so not notarised), and a zip
# of it: dist/Sharpsight-VERSION-macos-arm64.zip. Run on a Mac from the repo root:
#
#   sh scripts/package-mac.sh [DEPS]    (DEPS: deps/mac by default; built if it's missing)
set -eu

DEPS=${1:-deps/mac}
[ -f "$DEPS/lib/libavcodec.dylib" ] || sh scripts/build-mac-deps.sh "$DEPS"
DEPS=$(cd "$DEPS" && pwd)
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
# The bundle's version is numbers only: 1.1.0-beta.1 is 1.1.0.
SHORT=${VERSION%%-*}
export MACOSX_DEPLOYMENT_TARGET=13.0
export CARGO_TARGET_DIR=target-mac-release

SHARPSIGHT_FFMPEG_DIR="$DEPS" cargo build --locked --release -p sharpsight

APP=dist/Sharpsight.app
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Frameworks" "$APP/Contents/Resources/licenses"
cp "$CARGO_TARGET_DIR/release/sharpsight" "$APP/Contents/MacOS/"
strip -x "$APP/Contents/MacOS/sharpsight"
install_name_tool -add_rpath @executable_path/../Frameworks "$APP/Contents/MacOS/sharpsight"
for f in libavformat.62 libavcodec.62 libavutil.60 libswscale.9 libswresample.6 libfribidi.0 libass.9; do
    cp -L "$DEPS/lib/$f.dylib" "$APP/Contents/Frameworks/"
done

# The icon, from the 1080 px Store logo.
SET=$(mktemp -d)/Sharpsight.iconset
mkdir -p "$SET"
for s in 16 32 128 256 512; do
    sips -z $s $s packaging/msix/store/store-logo-1080.png --out "$SET/icon_${s}x${s}.png" >/dev/null
    sips -z $((s * 2)) $((s * 2)) packaging/msix/store/store-logo-1080.png --out "$SET/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$SET" -o "$APP/Contents/Resources/Sharpsight.icns"
rm -rf "$(dirname "$SET")"

cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>Sharpsight</string>
    <key>CFBundleDisplayName</key><string>Sharpsight</string>
    <key>CFBundleIdentifier</key><string>io.github.evulnet.sharpsight</string>
    <key>CFBundleExecutable</key><string>sharpsight</string>
    <key>CFBundleIconFile</key><string>Sharpsight</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>$SHORT</string>
    <key>CFBundleVersion</key><string>$VERSION</string>
    <key>LSMinimumSystemVersion</key><string>$MACOSX_DEPLOYMENT_TARGET</string>
    <key>LSArchitecturePriority</key><array><string>arm64</string></array>
    <key>LSApplicationCategoryType</key><string>public.app-category.entertainment</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
EOF

# Licences: Sharpsight's, each library's, and every Rust crate compiled in.
R="$APP/Contents/Resources"
cp LICENSE-MIT LICENSE-APACHE "$R/"
B="$DEPS/build"
mkdir -p "$R/licenses/ffmpeg" "$R/licenses/fribidi" "$R/licenses/libass" "$R/licenses/freetype" "$R/licenses/harfbuzz"
cp "$B"/ffmpeg-*/LICENSE.md "$B"/ffmpeg-*/COPYING.LGPLv2.1 "$R/licenses/ffmpeg/"
cp "$B"/fribidi-*/COPYING "$R/licenses/fribidi/"
cp "$B"/libass-*/COPYING "$R/licenses/libass/"
cp "$B"/freetype-*/docs/FTL.TXT "$R/licenses/freetype/"
cp "$B"/harfbuzz-*/COPYING "$R/licenses/harfbuzz/"
{
    cat packaging/THIRD-PARTY-mac.txt
    echo
    echo "Rust crates compiled into sharpsight (name version: licence):"
    echo
    cargo tree --locked -p sharpsight -e normal --target aarch64-apple-darwin --prefix none -f "{p}: {l}" |
        sed -e 's/ (\*)$//' -e 's/^\([^ ]*\) v/\1 /' -e 's/ ([^)]*):/:/' |
        grep -v '^sharpsight' | sort -u
} > "$R/THIRD-PARTY.txt"

# Everything the app loads must be in it or macOS's own.
bad=0
for f in "$APP/Contents/MacOS/sharpsight" "$APP"/Contents/Frameworks/*.dylib; do
    for dep in $(otool -L "$f" | tail -n +2 | awk '{print $1}'); do
        case $dep in
        /usr/lib/* | /System/Library/*) ;;
        @rpath/*) [ -f "$APP/Contents/Frameworks/${dep#@rpath/}" ] || { echo "MISSING: $f needs $dep"; bad=1; } ;;
        *) echo "OUTSIDE: $f needs $dep"; bad=1 ;;
        esac
    done
done
[ $bad = 0 ]

# Signed ad hoc, inside out (Apple silicon won't run unsigned code).
codesign --force --sign - "$APP"/Contents/Frameworks/*.dylib
codesign --force --sign - "$APP"
codesign --verify --deep --strict "$APP"

ZIP="dist/Sharpsight-$VERSION-macos-arm64.zip"
rm -f "$ZIP"
ditto -c -k --keepParent "$APP" "$ZIP"
echo "$ZIP"
