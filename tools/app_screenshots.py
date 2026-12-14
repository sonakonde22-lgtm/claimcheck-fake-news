"""Screenshots of the running app and API docs for the report.

Usage: start `streamlit run app/streamlit_app.py` and `uvicorn api.main:app --port 8000`,
then: python tools/app_screenshots.py   (needs `pip install playwright && playwright install chromium`)
"""
import asyncio
import os
from pathlib import Path

from playwright.async_api import async_playwright

OUT = str(Path(__file__).resolve().parents[1] / "reports/figures") + "/"
CHROME = os.environ.get("CHROME_PATH")  # optional path to a local Chrome


async def main():
    async with async_playwright() as p:
        kw = {"executable_path": CHROME} if CHROME else {}
        b = await p.chromium.launch(args=["--no-sandbox"], **kw)
        pg = await b.new_page(viewport={"width": 1440, "height": 1050}, device_scale_factor=1.5)
        await pg.goto("http://localhost:8501", wait_until="networkidle")
        await pg.wait_for_timeout(6000)
        # tab 1: pick an example and assess
        await pg.get_by_placeholder("Paste a claim made by a public figure…").fill(
            "Under the new health care law, premiums for every family will double next year.")
        await pg.get_by_placeholder("e.g. taxes,economy").fill("health-care")
        await pg.get_by_placeholder("e.g. a tv ad").fill("a campaign rally")
        await pg.keyboard.press("Tab")
        await pg.wait_for_timeout(1500)
        await pg.get_by_role("button", name="Assess claim").click()
        await pg.wait_for_timeout(4000)
        await pg.screenshot(path=OUT + "screen_app_check.png", full_page=True)
        tabs = pg.get_by_role("tab")
        await tabs.nth(1).click(); await pg.wait_for_timeout(5000)
        await pg.screenshot(path=OUT + "screen_app_queue.png")
        await tabs.nth(2).click(); await pg.wait_for_timeout(2500)
        await pg.get_by_role("button", name="🚩 Likely false").click(); await pg.wait_for_timeout(3500)
        await pg.screenshot(path=OUT + "screen_app_learn.png")
        await tabs.nth(3).click(); await pg.wait_for_timeout(4000)
        await pg.screenshot(path=OUT + "screen_app_insights.png")
        await pg.goto("http://localhost:8000/docs", wait_until="networkidle")
        await pg.wait_for_timeout(2500)
        await pg.screenshot(path=OUT + "screen_api_docs.png")
        await b.close()

asyncio.run(main())
