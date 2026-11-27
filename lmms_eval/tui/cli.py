#!/usr/bin/env python3
from __future__ import annotations

import atexit
import os
import secrets
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

TUI_TOKEN_ENV = "LMMS_EVAL_TUI_TOKEN"


def wait_for_server(url: str, timeout: float = 30.0, token: str | None = None) -> bool:
    import urllib.error
    import urllib.request

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    start = time.time()
    while time.time() - start < timeout:
        try:
            urllib.request.urlopen(urllib.request.Request(f"{url}/health", headers=headers), timeout=1)
            return True
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.3)
    return False


def check_web_built() -> bool:
    dist_dir = Path(__file__).parent / "web" / "dist"
    return (dist_dir / "index.html").exists()


def build_web_ui() -> bool:
    web_dir = Path(__file__).parent / "web"
    if not (web_dir / "package.json").exists():
        print("Web UI source not found", file=sys.stderr)
        return False

    print("Building web UI...")

    if not (web_dir / "node_modules").exists():
        result = subprocess.run(["npm", "install"], cwd=web_dir)
        if result.returncode != 0:
            print("Failed to install dependencies", file=sys.stderr)
            return False

    result = subprocess.run(["npm", "run", "build"], cwd=web_dir)
    if result.returncode != 0:
        print("Failed to build web UI", file=sys.stderr)
        return False

    return True


def main() -> int:
    port = int(os.environ.get("LMMS_SERVER_PORT", "8000"))
    server_url = f"http://localhost:{port}"

    if not check_web_built():
        if not build_web_ui():
            return 1

    # Passed to the server via the environment (not argv, which other local users can read).
    token = os.environ.get(TUI_TOKEN_ENV, "").strip() or secrets.token_urlsafe(32)
    server_env = {**os.environ, TUI_TOKEN_ENV: token}
    access_url = f"{server_url}/?token={token}"

    print(f"Starting LMMs-Eval Web UI on {server_url}")
    print(f"Open the UI with this URL (it contains your access token):\n    {access_url}")
    print("Opening browser...")
    webbrowser.open(access_url)
    print("Press Ctrl+C to stop\n")

    server_process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "lmms_eval.tui.server:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        env=server_env,
    )

    try:
        server_process.wait()
        return 0
    except KeyboardInterrupt:
        print("\nStopping server...")
        server_process.terminate()
        try:
            server_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_process.kill()
        return 0


if __name__ == "__main__":
    sys.exit(main())
