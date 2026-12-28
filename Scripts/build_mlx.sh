#!/bin/sh
# Xcode baut die MLX-Bibliothek; main.cpp wird im bisherigen Target kompiliert.
set -eu

phenex_root="${PROJECT_DIR:-$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)}"
phenex_configuration="${CONFIGURATION:-Release}"

if command -v cmake >/dev/null 2>&1; then
    phenex_cmake="$(command -v cmake)"
elif [ -x /opt/homebrew/bin/cmake ]; then
    phenex_cmake=/opt/homebrew/bin/cmake
else
    echo 'error: CMake fehlt. Bitte CMake installieren.' >&2
    exit 1
fi

"$phenex_cmake" -S "$phenex_root" -B "$phenex_root/build-main-gpu" -G Xcode \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=27.2
"$phenex_cmake" --build "$phenex_root/build-main-gpu" \
    --config "$phenex_configuration" --target mlx --parallel 4
