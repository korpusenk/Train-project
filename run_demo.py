"""Run the complete demo from a clean checkout with Python 3.12."""
from pathlib import Path
import os
import subprocess
import sys
import venv

root = Path(__file__).resolve().parent
env = root / ".venv"
python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(*args):
    subprocess.run([str(python), "-m", *args], cwd=root, check=True,
                   env={**os.environ, "PYTHONUTF8": "1"})


if __name__ == "__main__":
    if not python.exists():
        venv.create(env, with_pip=True)
    run("pip", "install", "--disable-pip-version-check", "-q", "-r", "requirements.txt", "pytest==9.2.0")
    if not (root / "data/processed/passengers.csv").exists():
        run("src.data_generation")
    run("src.analyze_data")
    run("src.train_model")
    run("pytest", "-q")
    if "--check" not in sys.argv:
        run("streamlit", "run", "app.py", "--server.address=127.0.0.1",
            "--browser.gatherUsageStats=false")
