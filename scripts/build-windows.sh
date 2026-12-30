#!/usr/bin/env bash
# Build dist/PhononModeViewer-<version>-setup.exe (installer) and the portable .exe, on Linux or WSL.
# Needs scripts/get-toolchain.sh once (or mingw-w64 and nsis installed by the system).
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
if [ -d .toolchain/usr/bin ]; then
  export PATH="$root/.toolchain/usr/bin:$PATH" NSISDIR="$root/.toolchain/usr/share/nsis"
fi
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
# one self-contained .exe: the C and C++ runtime libraries are linked statically
libs=$(dirname "$(x86_64-w64-mingw32-g++ -print-file-name=libstdc++.a)")
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-gcc
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_RUSTFLAGS="-C target-feature=+crt-static -C link-arg=-static -L native=$libs"
export CXXSTDLIB_x86_64_pc_windows_gnu=static=stdc++
cargo build --release --target x86_64-pc-windows-gnu "$@"
mkdir -p dist
makensis -V2 -DVERSION="$version" -DROOT="$root" -DOUT="$root/dist/PhononModeViewer-$version-setup.exe" packaging/installer.nsi
cp target/x86_64-pc-windows-gnu/release/phonon-mode-viewer.exe "dist/PhononModeViewer-$version-portable.exe"
ls -lh dist
