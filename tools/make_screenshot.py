"""Create docs/figures/app_screenshot.png from the running app.

Usage (app must be running on http://localhost:5000):
    pip install playwright
    playwright install chromium
    python tools/make_screenshot.py
"""
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures" / "app_screenshot.png"
EXAMPLE = "Severe leakage"   # button to click before the screenshot

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    page.goto("http://localhost:5000/")
    page.get_by_role("button", name=EXAMPLE).click()
    page.wait_for_selector("#results-panel.show")
    page.wait_for_timeout(1200)          # let the smooth scroll finish
    page.screenshot(path=str(OUT))
    browser.close()
print("Saved", OUT)
