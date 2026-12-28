"""Headless Playwright probe for Three.js/HTML5 scenes (console cleanliness and slider-diff verification)."""

from __future__ import annotations

import functools
import http.server
import socketserver
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from paper2lab.config import detect_chrome_executable
from paper2lab.core.state import ProbeReport


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()


def _start_local_server(directory: Path) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(_QuietHandler, directory=str(directory))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def run_threejs_with_l1_probe(
    html_path: Path,
    artifacts_dir: Path,
    run_id: str,
    chrome_executable: str | None = None,
) -> dict[str, Any]:
    """Open a Three.js/HTML5 page in headless Chromium to check console errors, blank frames, and slider coupling."""
    out_dir = artifacts_dir / run_id / "threejs"
    out_dir.mkdir(parents=True, exist_ok=True)
    before_png = out_dir / "frame_before.png"
    after_png = out_dir / "frame_after.png"

    exe = chrome_executable or detect_chrome_executable()
    httpd, port = _start_local_server(html_path.parent)
    url = f"http://127.0.0.1:{port}/{html_path.name}"

    console_errors: list[str] = []
    state_before: Any = None
    state_after: Any = None
    slider_tested = False
    has_canvas = False
    canvas_blank = False

    try:
        with sync_playwright() as p:
            launch_kwargs: dict[str, Any] = {
                "headless": True,
                "args": [
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                ],
            }
            if exe:
                launch_kwargs["executable_path"] = exe

            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            page.on("pageerror", lambda err: console_errors.append(f"pageerror: {err}"))
            page.on(
                "console",
                lambda msg: console_errors.append(f"console.{msg.type}: {msg.text}")
                if msg.type == "error"
                else None,
            )

            page.goto(url, wait_until="networkidle", timeout=20_000)
            page.wait_for_timeout(450)
            has_canvas = page.locator("canvas").count() > 0
            canvas_blank = False
            if has_canvas:
                canvas_blank = bool(
                    page.evaluate(
                        """() => {
                            const c = document.querySelector('canvas');
                            if (!c || c.width === 0 || c.height === 0) return true;
                            try {
                                const ctx2d = c.getContext('2d');
                                if (!ctx2d) return false; // Skip WebGL (preserveDrawingBuffer=false causes drawImage false blanks)
                                const thumb = document.createElement('canvas');
                                thumb.width = 32;
                                thumb.height = 32;
                                const tctx = thumb.getContext('2d');
                                if (!tctx) return false;
                                tctx.drawImage(c, 0, 0, 32, 32);
                                const data = tctx.getImageData(0, 0, 32, 32).data;
                                let sum = 0, sumSq = 0, opaque = 0, n = data.length / 4;
                                for (let i = 0; i < data.length; i += 4) {
                                    if (data[i+3] > 0) opaque++;
                                    const lum = (data[i] + data[i+1] + data[i+2]) / 3;
                                    sum += lum; sumSq += lum * lum;
                                }
                                if (opaque === 0) return true;
                                const mean = sum / Math.max(n, 1);
                                const variance = Math.max(0, sumSq / Math.max(n, 1) - mean * mean);
                                return Math.sqrt(variance) <= 1.0;
                            } catch (e) { return false; }
                        }"""
                    )
                )
            state_before = page.evaluate("() => window.__SIM_STATE__ ?? null")
            page.screenshot(path=str(before_png))

            # Active perturbation test: drag range slider to verify UI -> canvas coupling
            sliders = page.locator("input[type='range']")
            if sliders.count() > 0:
                slider_tested = True
                sliders.first.evaluate(
                    """(el) => {
                        const minV = parseFloat(el.min || '0');
                        const maxV = parseFloat(el.max || '1');
                        const curV = parseFloat(el.value || '0');
                        el.value = Math.abs(curV - maxV) > 1e-6 ? String(maxV) : String(minV);
                        el.dispatchEvent(new Event('input', { bubbles: true }));
                        el.dispatchEvent(new Event('change', { bubbles: true }));
                    }"""
                )
                page.wait_for_timeout(450)
                state_after = page.evaluate("() => window.__SIM_STATE__ ?? null")
            else:
                state_after = state_before

            page.screenshot(path=str(after_png))
            browser.close()
    except Exception as exc:
        console_errors.append(f"playwright_exception: {exc}")
    finally:
        httpd.shutdown()
        httpd.server_close()

    pixel_std = 0.0
    pixel_diff = 0.0
    if before_png.exists() and after_png.exists():
        arr_b = np.asarray(Image.open(before_png).convert("RGB"), dtype=np.float32)
        arr_a = np.asarray(Image.open(after_png).convert("RGB"), dtype=np.float32)
        pixel_std = float(arr_b.std())
        pixel_diff = float(np.abs(arr_a - arr_b).mean())

    if not has_canvas:
        console_errors.append("Missing <canvas> element; artifact does not appear to be an HTML/WebGL animation")
    elif canvas_blank:
        console_errors.append("Detected blank or uniform-color <canvas>; nothing rendered")
    if not slider_tested:
        console_errors.append("Missing <input type='range'> slider; cannot verify interactive state coupling")
    if pixel_std <= 1.5:
        console_errors.append(f"Initial frame pixel std too low ({pixel_std:.2f}); likely blank WebGL canvas")

    state_changed = state_before != state_after
    interaction_ok = slider_tested and (pixel_diff > 0.2 or state_changed)
    if slider_tested and not interaction_ok:
        console_errors.append(
            f"Dead slider: pixel diff={pixel_diff:.3f} and window.__SIM_STATE__ unchanged"
        )

    passed = len(console_errors) == 0 and interaction_ok
    summary = (
        f"Three.js L1 probe passed: no errors, frame std={pixel_std:.2f}, interaction diff={pixel_diff:.2f}"
        if passed
        else f"Three.js L1 probe failed: {' | '.join(console_errors[:3])}"
    )

    report = ProbeReport(
        modality="threejs_html",
        passed=passed,
        console_errors=console_errors,
        interaction_verified=interaction_ok,
        state_diff_score=round(pixel_diff, 4),
        diagnostic_summary=summary,
        frame_paths=[str(p) for p in (before_png, after_png) if p.exists()],
    )
    return {"report": report.model_dump()}
