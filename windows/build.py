"""Build the offline Windows demo from a clean Python 3.12 x64 venv."""
from pathlib import Path
import os
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(sys.base_prefix)
SITE = Path(sys.prefix) / "Lib/site-packages"
CSC = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"


def include_tree(archive, directory, target, exclude=()):
    for path in directory.rglob("*"):
        rel = path.relative_to(directory)
        if rel.parts[0] in exclude or "__pycache__" in rel.parts:
            continue
        if path.is_file() and path.suffix not in (".pyc", ".pyo"):
            archive.write(path, target / rel)


def build(out):
    if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix or sys.maxsize < 2**32:
        raise RuntimeError("Use a clean CPython 3.12 x64 virtual environment")
    out.mkdir(exist_ok=True, parents=True)
    exe = out / "Start.exe"
    subprocess.run([str(CSC), "/nologo", "/target:winexe", "/platform:x64",
                    "/out:" + str(exe), str(ROOT / "windows/Start.cs")], check=True)
    target = Path("Train-project")
    rt = target / "runtime"
    with zipfile.ZipFile(out / "MTUSI-Windows.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        z.write(exe, target / exe.name)
        files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
        for f in filter(None, files):
            z.write(ROOT / f, target / f)
        for f in ["python.exe", "pythonw.exe", "python312.dll", "python3.dll",
                  "vcruntime140.dll", "vcruntime140_1.dll", "LICENSE.txt"]:
            z.write(BASE / f, rt / f)
        include_tree(z, BASE / "Lib", rt / "Lib", ("test", "site-packages", "ensurepip", "idlelib"))
        for folder in ("DLLs", "tcl"):
            include_tree(z, BASE / folder, rt / folder)
        include_tree(z, SITE, rt / "Lib/site-packages", ("pip",))
        z.writestr(str(rt / "versions.txt").replace("\\", "/"),
                   subprocess.check_output([sys.executable, "-m", "pip", "freeze"]))


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
