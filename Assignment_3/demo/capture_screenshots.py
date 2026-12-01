"""Capture fallback screenshots of the demo workbench (ui/) for the presentation.

Start the server first:   python -B ui/server.py --port 8765 --quiet
Then run:                 python -B Assignment_3/demo/capture_screenshots.py

Uses the locally installed Chrome through Playwright. Writes PNGs next to this file.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8765"
OUT = Path(__file__).resolve().parent
TABS = ["overview", "tasks", "ablations", "corpus", "retrieval"]


def wait_ready(timeout: float = 120) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{BASE}/api/health", timeout=5) as r:
                return json.load(r)
        except Exception:
            time.sleep(1)
    sys.exit("demo server did not become ready")


def main() -> None:
    print("health:", wait_ready())
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page.goto(BASE + "/", wait_until="networkidle")
        page.wait_for_timeout(1500)
        for i, tab in enumerate(TABS, 1):
            page.click(f'button.nav-item[data-tab="{tab}"]')
            page.wait_for_timeout(1500)
            page.screenshot(path=str(OUT / f"{i:02d}_{tab}.png"), full_page=False)
            print("saved", tab)

        # Live input-to-output run on the inference tab with each preset that exists.
        page.click('button.nav-item[data-tab="inference"]')
        page.wait_for_timeout(1000)
        presets = page.eval_on_selector_all("#infer-preset option", "els => els.map(e => [e.value, e.textContent.trim()])")
        print("presets:", presets[:10])
        chosen = [v for v, _ in presets if v][:2] or [None]
        for j, value in enumerate(chosen, 1):
            if value is not None:
                page.select_option("#infer-preset", value)
                page.wait_for_timeout(800)
            page.click("#run-predict-btn")
            page.wait_for_function(
                "() => { const h = document.querySelector('#predict-result-host'); return h && h.innerText.trim().length > 20; }",
                timeout=600_000,
            )
            page.wait_for_timeout(800)
            page.screenshot(path=str(OUT / f"06_inference_{j}.png"), full_page=True)
            print("saved inference", j, page.inner_text("#predict-result-host")[:300].replace("\n", " | "))
        browser.close()


if __name__ == "__main__":
    main()
