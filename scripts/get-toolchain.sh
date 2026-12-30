#!/usr/bin/env bash
# Unpack the Windows cross-compiler (mingw-w64) and the installer builder (NSIS) into .toolchain/,
# from the Ubuntu/Debian packages. No root needed, nothing is installed system-wide.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .toolchain/debs && cd .toolchain/debs
apt-get download gcc-mingw-w64-x86-64-posix gcc-mingw-w64-x86-64-posix-runtime gcc-mingw-w64-base \
  g++-mingw-w64-x86-64-posix binutils-mingw-w64-x86-64 mingw-w64-x86-64-dev mingw-w64-common nsis nsis-common
for d in *.deb; do dpkg -x "$d" ..; done
cd ../usr/bin
for t in gcc g++; do ln -sf "x86_64-w64-mingw32-$t-posix" "x86_64-w64-mingw32-$t"; done
rustup target add x86_64-pc-windows-gnu
