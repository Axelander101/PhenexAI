"""Einrichtung: python3 Chat/setup_desktop.py"""
from pathlib import Path
import os
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
venv = root / "Chat/.venv"
python = venv / "bin/python"
if not python.exists():
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
subprocess.run([str(python), "-m", "pip", "install", "-r", str(root / "Chat/requirements.txt")], check=True)
subprocess.run([str(python), str(root / "Chat/build_backend.py")], check=True)
environment = os.environ.copy()
environment["QT_QPA_PLATFORM"] = "offscreen"
subprocess.run([str(python), str(root / "Chat/make_app.py"), "--desktop"], env=environment, check=True)
print("Fertig. Phenex kann per Doppelklick auf dem Desktop gestartet werden.")
