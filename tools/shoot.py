"""Render the visualizer in headless Chromium and save a screenshot."""
import sys
import time
from playwright.sync_api import sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765"
out = sys.argv[2] if len(sys.argv) > 2 else "/workspace/ai-viz/visualizer_preview.png"
wait = float(sys.argv[3]) if len(sys.argv) > 3 else 9.0

with sync_playwright() as p:
    b = p.chromium.launch(args=[
        "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
        "--ignore-gpu-blocklist", "--enable-webgl", "--no-sandbox",
    ])
    pg = b.new_page(viewport={"width": 1100, "height": 700}, device_scale_factor=1)
    errors = []
    pg.on("console", lambda m: errors.append(m.type + ": " + m.text) if m.type == "error" else None)
    pg.on("pageerror", lambda e: errors.append("pageerror: " + str(e)))
    pg.goto(url, wait_until="domcontentloaded")
    time.sleep(wait)
    pg.screenshot(path=out, timeout=120000, animations="disabled")
    hud = pg.evaluate("document.getElementById('chord').textContent")
    stat = pg.evaluate("document.getElementById('stat').textContent")
    key = pg.evaluate("document.getElementById('key').textContent")
    bpm = pg.evaluate("document.getElementById('bpm').textContent")
    beats = pg.evaluate("document.getElementById('beats').textContent")
    bars = pg.evaluate("document.getElementById('bars').textContent")
    b.close()
print("screenshot:", out)
print("hud chord=%s key=%s bpm=%s beats=%s bars=%s status=%s" % (hud, key, bpm, beats, bars, stat))
if errors:
    print("console errors:")
    for e in errors[:10]:
        print("  ", e)
else:
    print("no console errors")
