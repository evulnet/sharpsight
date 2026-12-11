#!/bin/sh
# Builds the libraries the Mac app ships, from source, on a Mac (Apple silicon, Xcode's
# command line tools): FFmpeg's shared libraries (LGPL: no GPL parts, VideoToolbox on), and
# libass with FriBidi as dylibs, FreeType and HarfBuzz built into libass. Each tarball's
# checked against the sha256 pinned here. Everything's installed under DEST (deps/mac by
# default) with @rpath install names, for macOS 13 and newer; sharpsight-media builds
# against it with SHARPSIGHT_FFMPEG_DIR=DEST.
#
#   sh scripts/build-mac-deps.sh [DEST]
set -eu

DEST=$(mkdir -p "${1:-deps/mac}" && cd "${1:-deps/mac}" && pwd)
WORK="$DEST/build"
STATIC="$WORK/static"
export MACOSX_DEPLOYMENT_TARGET=13.0
# Nothing from Homebrew or MacPorts gets found and built in.
export PKG_CONFIG_LIBDIR="$STATIC/lib/pkgconfig:$DEST/lib/pkgconfig"
JOBS=$(sysctl -n hw.ncpu)

FFMPEG=ffmpeg-8.1.4
FREETYPE=freetype-2.15.0
FRIBIDI=fribidi-1.0.18
HARFBUZZ=harfbuzz-15.2.0
LIBASS=libass-0.17.5

fetch() { # name url sha256
    mkdir -p "$WORK"
    if [ ! -f "$WORK/$1.tar.xz" ]; then
        curl -sSfL -o "$WORK/$1.tar.xz.part" "$2"
        mv "$WORK/$1.tar.xz.part" "$WORK/$1.tar.xz"
    fi
    echo "$3  $WORK/$1.tar.xz" | shasum -a 256 -c - >/dev/null || { echo "$1: wrong sha256" >&2; exit 1; }
    rm -rf "${WORK:?}/$1"
    tar -xf "$WORK/$1.tar.xz" -C "$WORK"
    cd "$WORK/$1"
}

fetch $FFMPEG https://ffmpeg.org/releases/$FFMPEG.tar.xz \
    8155bdaf6640bfcec206d543a152832d1737a225eb64edf7d9e4f912f0f04bac
./configure --prefix="$DEST" --install-name-dir=@rpath \
    --enable-shared --disable-static --disable-programs --disable-doc \
    --disable-avdevice --disable-avfilter \
    --enable-videotoolbox --enable-audiotoolbox \
    --disable-sdl2 --disable-libxcb --disable-xlib --disable-lzma \
    --extra-cflags="-mmacosx-version-min=$MACOSX_DEPLOYMENT_TARGET" \
    --extra-ldflags="-mmacosx-version-min=$MACOSX_DEPLOYMENT_TARGET" > configure.log
grep -q "^License: LGPL version 2.1 or later" configure.log || { echo "FFmpeg isn't LGPL" >&2; exit 1; }
make -j"$JOBS" >/dev/null
make install >/dev/null

fetch $FRIBIDI https://github.com/fribidi/fribidi/releases/download/v${FRIBIDI#fribidi-}/$FRIBIDI.tar.xz \
    1de5e8073d035388b71d0b2d452b1da1f8caeea8a7702997b401fe1b6250727f
./configure --prefix="$DEST" --enable-shared --disable-static >/dev/null
# The library alone (the command-line tool's man page wants help2man).
make -C lib -j"$JOBS" >/dev/null
make -C lib install >/dev/null
mkdir -p "$DEST/lib/pkgconfig"
cp fribidi.pc "$DEST/lib/pkgconfig/"

fetch $FREETYPE https://download.savannah.gnu.org/releases/freetype/$FREETYPE.tar.xz \
    93cd47eb719c325107f2d3cf087d06299e944c3b48a40b55537302304dea1dd5
CFLAGS="-O2 -fPIC" ./configure --prefix="$STATIC" --disable-shared --enable-static \
    --with-zlib=no --with-bzip2=no --with-png=no --with-harfbuzz=no --with-brotli=no >/dev/null
make -j"$JOBS" >/dev/null
make install >/dev/null

# HarfBuzz as one translation unit (its harfbuzz.cc), with FreeType for libass.
fetch $HARFBUZZ https://github.com/harfbuzz/harfbuzz/releases/download/${HARFBUZZ#harfbuzz-}/$HARFBUZZ.tar.xz \
    e2ec49090744383cdbe7df808c1cedaafba06a97be8dc4211fe546ba585f12cb
c++ -O2 -fPIC -std=c++17 -DHAVE_FREETYPE=1 -I"$STATIC/include/freetype2" -c src/harfbuzz.cc -o harfbuzz.o
ar rcs "$STATIC/lib/libharfbuzz.a" harfbuzz.o
mkdir -p "$STATIC/include/harfbuzz"
cp src/hb.h src/hb-*.h "$STATIC/include/harfbuzz/"
cat > "$STATIC/lib/pkgconfig/harfbuzz.pc" <<EOF
Name: harfbuzz
Description: HarfBuzz, built as one file
Version: ${HARFBUZZ#harfbuzz-}
Requires: freetype2
Libs: -L$STATIC/lib -lharfbuzz -lc++
Cflags: -I$STATIC/include/harfbuzz
EOF

fetch $LIBASS https://github.com/libass/libass/releases/download/${LIBASS#libass-}/$LIBASS.tar.xz \
    2dca25c0e0c837ddf00b52011b3f82cac1e4ddd3ad018227806b0c2288864acc
./configure --prefix="$DEST" --enable-shared --disable-static \
    --disable-fontconfig --enable-coretext --disable-libunibreak \
    --disable-require-system-font-provider >/dev/null
make -j"$JOBS" >/dev/null
make install >/dev/null

# @rpath install names throughout, so the app finds them in Contents/Frameworks.
cd "$DEST/lib"
for f in libfribidi.0.dylib libass.9.dylib; do
    install_name_tool -id "@rpath/$f" "$f"
done
install_name_tool -change "$DEST/lib/libfribidi.0.dylib" @rpath/libfribidi.0.dylib libass.9.dylib

# Nothing may come from outside the system and these.
bad=0
for f in libav*.dylib libsw*.dylib libfribidi.0.dylib libass.9.dylib; do
    [ -L "$f" ] && continue
    if otool -L "$f" | tail -n +2 | awk '{print $1}' | grep -vE '^(/usr/lib/|/System/Library/|@rpath/)'; then
        echo "$f links something outside the system" >&2
        bad=1
    fi
done
[ $bad = 0 ]
echo "built into $DEST"
