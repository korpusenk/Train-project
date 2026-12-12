"""Local Streamlit launcher. Close this window to stop its own server."""
from pathlib import Path
import os
import socket
import subprocess
import sys
import time
import tkinter as tk
from tkinter import ttk
from urllib.request import build_opener, ProxyHandler
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
PORTABLE = ROOT / "runtime/python.exe"
PYTHON = PORTABLE if PORTABLE.exists() else ROOT / ".venv/Scripts/python.exe"
LOG = ROOT / "launch.log"
opener = build_opener(ProxyHandler({}))


class Launcher:
    def __init__(self, window):
        self.window = window
        self.process = None
        self.url = None
        self.log = LOG.open("w", encoding="utf-8")
        window.title("Пассажиропоток • МТУСИ")
        window.geometry("510x235")
        window.resizable(False, False)
        panel = ttk.Frame(window, padding=22)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="Прогноз пассажиропотока", font=("Segoe UI", 17, "bold")).pack(anchor="w")
        self.status = ttk.Label(panel, text="Подготовка приложения…", wraplength=455, font=("Segoe UI", 10))
        self.status.pack(anchor="w", pady=16)
        self.open_button = ttk.Button(panel, text="Открыть в браузере", command=self.open, state="disabled")
        self.open_button.pack(side="left", anchor="s")
        ttk.Button(panel, text="Остановить и закрыть", command=self.stop).pack(side="right", anchor="s")
        window.protocol("WM_DELETE_WINDOW", self.stop)
        window.after(50, self.prepare)

    def start(self, args):
        try:
            self.process = subprocess.Popen(
                args, cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW,
                env={**os.environ, "PYTHONUTF8": "1", "PYTHONNOUSERSITE": "1"},
                stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            self.window.after(300, self.poll)
        except OSError as exc:
            self.status.config(text=f"Не удалось запустить приложение. {exc}")

    def prepare(self):
        if PORTABLE.exists():
            self.status.config(text="Обучаем две модели на 1 344 наблюдениях…")
            self.start([PYTHON, "-E", "-s", "-B", "-X", "utf8", "-m", "src.train_model"])
        else:
            self.status.config(text="Устанавливаем библиотеки и проверяем проект. При первом запуске нужен интернет.")
            self.start([Path(sys.executable).with_name("python.exe"), ROOT / "run_demo.py", "--check"])

    def serve(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.ready = False
        self.deadline = time.monotonic() + 90
        self.status.config(text="Открываем приложение…")
        self.start([PYTHON, "-E", "-s", "-B", "-X", "utf8", "-m", "streamlit", "run", "app.py",
                    "--server.address=127.0.0.1", f"--server.port={port}",
                    "--server.headless=true", "--server.fileWatcherType=none",
                    "--browser.gatherUsageStats=false"])

    def poll(self):
        code = self.process.poll()
        if code is not None:
            if not self.url and code == 0:
                self.serve()
            else:
                self.open_button.config(state="disabled")
                self.status.config(text="Приложение остановлено. Проверьте launch.log в папке проекта.")
            return
        if self.url and not self.ready:
            if time.monotonic() > self.deadline:
                self.process.terminate()
                self.status.config(text="Истекло время запуска. Проверьте launch.log.")
                return
            try:
                with opener.open(self.url + "/_stcore/health", timeout=0.25) as response:
                    self.ready = response.read().strip() == b"ok"
            except OSError:
                pass
            if self.ready:
                self.status.config(text=f"Приложение работает на {self.url}\nОставьте это окно открытым до конца показа.")
                self.open_button.config(state="normal")
                self.open()
        self.window.after(750, self.poll)

    def open(self):
        webbrowser.open(self.url)

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=5)
        self.log.close()
        self.window.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    Launcher(root)
    root.mainloop()
