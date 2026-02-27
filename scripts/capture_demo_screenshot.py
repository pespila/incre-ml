from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def wait_for_http(url: str, timeout_s: float = 60.0) -> None:
    deadline = time.time() + timeout_s
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:  # noqa: S310
                if 200 <= resp.status < 500:
                    return
        except Exception as exc:  # pragma: no cover - best effort polling
            last_error = exc
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for {url!r}. Last error: {last_error}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture a screenshot of the Streamlit demo"
    )
    parser.add_argument("--app", default="app.py", help="Path to Streamlit app")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--output", default="artifacts/demo-home.png")
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--settle-ms", type=int, default=3000)
    parser.add_argument("--timeout-s", type=float, default=90.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{args.port}"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(args.app),
            "--server.headless",
            "true",
            "--server.port",
            str(args.port),
            "--browser.gatherUsageStats",
            "false",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        wait_for_http(url, timeout_s=args.timeout_s)
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(
                viewport={"width": args.width, "height": args.height}
            )
            page.goto(
                url, wait_until="domcontentloaded", timeout=int(args.timeout_s * 1000)
            )
            page.wait_for_selector(
                "[data-testid='stAppViewContainer']",
                timeout=int(args.timeout_s * 1000),
            )
            page.wait_for_timeout(args.settle_ms)
            page.screenshot(path=str(out_path), full_page=True)
            browser.close()
        print(f"Saved screenshot to {out_path}")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
