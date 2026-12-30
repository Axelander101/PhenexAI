"""Build the C++ backend using the project's existing MLX/CMake setup."""
from pathlib import Path
import shutil
import subprocess

root = Path(__file__).resolve().parents[1]
cmake = shutil.which("cmake") or "/opt/homebrew/bin/cmake"
subprocess.run([cmake, "-S", str(root), "-B", str(root / "build-main-gpu"),
                "-G", "Xcode", "-DCMAKE_OSX_DEPLOYMENT_TARGET=27.2"], check=True)
subprocess.run([cmake, "--build", str(root / "build-main-gpu"), "--config", "Release",
                "--target", "phenex_chat_backend", "phenex_background_train", "PhenexVision", "phenex_vision_backend", "--parallel", "4"], check=True)
