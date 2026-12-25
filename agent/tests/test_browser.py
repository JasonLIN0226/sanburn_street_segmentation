"""Opt-in headless smoke test. Uses an isolated temporary ledger and synthetic reviewer."""

import os
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from streetops.api import create_app
from streetops.artifacts import example, verify_bundle
from streetops.config import Settings
from streetops.worker import run_one

pytestmark = [
    pytest.mark.browser,
    pytest.mark.skipif(
        os.getenv("STREETOPS_BROWSER") != "1", reason="Use --group browser and STREETOPS_BROWSER=1"
    ),
]


@pytest.fixture
def local_web(tmp_path):
    # Bind the port before starting the background service to avoid a port allocation race.
    cfg = Settings(tmp_path / "ui-test")
    app = create_app(cfg, embedded=True)
    job = example(app.state.store, "fixture", "ui-1")
    assert run_one(app.state.store, job) == "review"
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [s]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 12
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started
        yield f"http://127.0.0.1:{port}/", app.state.store, job
    finally:
        server.should_exit = True
        thread.join(timeout=12)
        s.close()
        assert not thread.is_alive()


def test_review_controls_and_versions(local_web, tmp_path, scan, envelope):
    from playwright.sync_api import expect, sync_playwright

    url, store, job = local_web
    errors = []
    requests = []
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel=os.getenv("STREETOPS_BROWSER_CHANNEL", "chrome"), headless=True
        )
        try:
            page = browser.new_page(viewport=dict(width=1440, height=900))
            page.set_default_timeout(18000)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("request", lambda request: requests.append(request.url))
            page.goto(url)
            ui = page.locator

            def shot(name):
                if folder := os.getenv("STREETOPS_SCREENSHOTS"):
                    path = Path(folder)
                    path.mkdir(exist_ok=True, parents=True)
                    page.wait_for_timeout(320)
                    page.screenshot(path=path / (name + ".png"), full_page=True)

            expect(ui("#sheet")).to_have_text("Camden, NJ · Sheet 16")
            expect(ui("#nchecks")).to_have_text("4")
            expect(ui("#nroads")).to_have_text("17")
            expect(ui("#mapState")).to_have_text("Preview")
            expect(ui("#download")).to_be_disabled()
            shot("workspace")
            ui("#activity").click()
            expect(ui("#stats")).to_be_visible()
            page.keyboard.press("Escape")
            for width in [390, 840, 1440]:
                page.set_viewport_size({"width": width, "height": 845})
                assert page.locator("body").evaluate("el=>el.scrollWidth<=window.innerWidth")
                if width == 390:
                    shot("mobile")
            for mode in ["source", "mask", "split", "overlay"]:
                ui(f'[data-mode="{mode}"]').click()
                expect(ui(f'[data-mode="{mode}"]')).to_have_attribute("aria-pressed", "true")
            ui('[data-tab="roads"]').click()
            expect(ui(".road")).to_have_count(17)
            ui('[data-tab="trace"]').click()
            expect(ui(".trace")).to_be_visible()
            ui('[data-tab="checks"]').click()
            ui('[data-focus="0"]').click()
            expect(ui("#mapState")).to_have_text("Native pixels", timeout=30000)
            shot("junction")
            ui('[data-tool="erase"]').click()
            box = ui("#map").bounding_box()
            x = box["x"] + box["width"] * 0.48
            y = box["y"] + box["height"] * 0.32
            page.mouse.click(x, y)
            expect(ui("#save")).to_be_visible()
            ui("#undo").click()
            expect(ui("#save")).to_be_hidden()
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x + 15, y + 4, steps=5)
            page.mouse.up()
            ui("#note").fill("Synthetic browser test. Remove trial stroke area.")
            ui("#save").click()
            ui("#confirm-yes").click()
            expect(ui("#version")).to_contain_text("Viewing v2", timeout=40000)
            expect(ui("#mapState")).to_have_text("Native pixels", timeout=30000)
            ui("#version").click()
            expect(ui("#readOnly")).to_contain_text("original draft")
            expect(ui("#mapState")).to_have_text("Native pixels", timeout=30000)
            ui("#version").click()
            expect(ui("#version")).to_contain_text("Viewing v2")
            expect(ui("#mapState")).to_have_text("Native pixels", timeout=30000)
            ui("#note").fill("Synthetic approval inside the test workspace.")
            expect(ui("#approve")).to_be_disabled()
            for check in ui("[data-ack]").all():
                check.check()
            ui("#approve").click()
            ui("#confirm-yes").click()
            expect(ui("#status")).to_have_text("Approved", timeout=30000)
            expect(ui("#download")).to_be_enabled()
            with page.expect_download(timeout=30000) as event:
                ui("#download").click()
            archive = tmp_path / "release.zip"
            event.value.save_as(archive)
            verified = verify_bundle(archive)
            assert verified["revision"] == 2 and verified["job"] == job
            assert store.decision(job)["reviewer"] == "local"
            ui("#submit").click()
            ui('input[name="name"]').fill("Contract fixture")
            ui('input[name="scan"]').set_input_files(
                {"name": "small.png", "mimeType": "image/png", "buffer": scan}
            )
            ui('input[name="replay"]').set_input_files(
                {"name": "plan.json", "mimeType": "application/json", "buffer": envelope}
            )
            ui('#new-job button[type="submit"]').click()
            expect(ui("#sheet")).to_have_text("Contract fixture")
            expect(ui("#status")).to_have_text("In review")
            ui("#queue").click()
            expect(ui(".job")).to_have_count(2)
            assert not errors and all(r.startswith((url, "blob:", "data:")) for r in requests)
            assert store.ledger()["requests"] == 0
        finally:
            browser.close()
