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
def local_web(tmp_path, request, scan, inventory, make_alternative, monkeypatch):
    # Bind the port before starting the background service to avoid a port allocation race.
    self_review = getattr(request, "param", None) == "self_review"
    cfg = Settings(tmp_path / "ui-test", live=self_review)
    # Never attach a live worker. The review job remains queued in this isolated test.
    app = create_app(cfg, embedded=not self_review)
    if self_review or getattr(request, "param", None) == "alternate":
        from streetops.store import Store

        job = make_alternative(Store(Settings(cfg.data, live=True)), scan, inventory)
    elif getattr(request, "param", None) in ("context", "handoff"):
        import hashlib
        import json
        from io import BytesIO

        from streetops.artifacts import submit

        if request.param == "handoff":
            from streetops import worker

            render = worker.render

            def suggest(*args, **kwargs):
                mask, alerts, roads = render(*args, **kwargs)
                alerts.append(
                    dict(
                        kind="escalation",
                        description="Confirm the proposed street end.",
                        box=[2, 3, 175, 96],
                        suggestion=[[22, 18], [140, 18], [140, 42], [22, 42]],
                    )
                )
                return mask, alerts, roads

            monkeypatch.setattr(worker, "render", suggest)
        road = inventory["roads"][0]
        road["polygon"][1:1] = [[60, 40], [120, 40]]
        road["fixed_edges"] = [1, 3, 5]
        road["inferred_edges"] = [dict(index=1, via="junction")]
        replay = json.dumps(
            dict(source_sha256=hashlib.sha256(scan).hexdigest(), inventory=inventory)
        ).encode()
        job = submit(
            app.state.store,
            BytesIO(scan),
            "Synthetic crossing",
            "replay",
            "fixture",
            "ui-2",
            replay=replay,
        )
        assert run_one(app.state.store, job) == "review"
    else:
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
            expect(ui("#download")).to_be_hidden()
            expect(ui("#note")).to_be_hidden()
            expect(ui("#tools")).to_be_hidden()
            expect(ui(".check-body:visible")).to_have_count(1)
            shot("workspace")
            ui("#ev-open").click()
            expect(ui("#interior")).to_be_visible()
            expect(ui("#street-results tbody tr")).to_have_count(2)
            expect(ui("#street-results tbody tr").first).to_contain_text("No memory")
            expect(ui("#street-results tbody tr").last).to_contain_text("Review rules")
            expect(ui("#street-results tbody tr").last).to_contain_text("/ 48")
            expect(ui("#notes")).to_be_hidden()
            expect(ui("#pilot")).to_be_hidden()
            shot("street-checks")
            for width in (320, 390, 760):
                page.set_viewport_size({"width": width, "height": 805})
                assert ui("#evals").evaluate("el=>el.scrollWidth<=el.clientWidth")
                assert ui("#street-results").evaluate("el=>el.scrollWidth<=el.clientWidth")
                expect(ui("#street-results tr").last.locator("td").last).to_be_visible()
                ui("#report-view").select_option("notes")
                expect(ui("#prior-results tbody tr")).to_have_count(4)
                expect(ui("#prior-results tbody tr").nth(2)).to_contain_text("0.054%")
                expect(ui("#prior-results tbody tr").nth(3)).to_contain_text("0.114%")
                expect(ui("#notes")).to_contain_text("127 sampled building interiors")
                assert ui("#prior-results").evaluate("el=>el.scrollWidth<=el.clientWidth")
                ui("#report-view").select_option("interior")
            page.set_viewport_size({"width": 1280, "height": 840})
            ui("#report-view").select_option("pilot")
            expect(ui("#ev-radius")).to_have_value("15")
            expect(ui("#ev-review")).to_contain_text("A03.1")
            expect(ui("#ev-review")).to_contain_text("92.86%")
            expect(ui("#ev-review")).to_contain_text("4 regions")
            expect(ui("#ev-review")).to_contain_text("1 extra · 3 missing")
            expect(ui("#ev-table")).to_be_hidden()
            expect(ui("#ev-targets")).to_be_hidden()
            expect(ui("#ev-query")).to_be_hidden()
            shot("evals")
            for value, expected in [(5, "59.77%"), (10, "85.71%"), (20, "96.20%"), (15, "92.86%")]:
                ui("#ev-radius").select_option(str(value))
                expect(ui("#ev-review")).to_contain_text(expected)
            ui("#report-view").select_option("usage")
            expect(ui("#stats")).to_be_visible()
            expect(ui("#dispatch")).to_contain_text("0 of 2 in use")
            expect(ui("#dispatch")).not_to_contain_text("Provider")
            expect(ui("#dispatch")).not_to_contain_text("skipped checks")
            page.keyboard.press("Escape")
            ui("#ev-open").click()
            expect(ui("#evals")).to_be_visible()
            ui("#report-view").select_option("pilot")
            ui("#pilot-more summary").click()
            expect(ui("#ev-outside")).to_contain_text("28,436")
            expect(ui("#ev-gate")).to_contain_text("Release blocked")
            expect(ui(".ev-row")).to_have_count(45)
            expect(ui("#ev-table tbody tr")).to_have_count(5)
            expect(ui("#ev-total")).to_contain_text("$1.10 across 4 runs")
            ui("#report-view").select_option("library")
            ui('[data-code="Q06"] summary').click()
            expect(ui('[data-code="Q06"] dd').first).to_be_visible()
            expect(ui('[data-code="Q06"] dd').first).to_be_in_viewport()
            shot("matrix")
            ui("#ev-group").select_option("Cost")
            expect(ui(".ev-row")).to_have_count(7)
            ui('#ev-status button[data-value="缺少证据"]').click()
            expect(ui(".ev-row")).to_have_count(2)
            ui("#ev-query").fill("C02")
            expect(ui(".ev-row")).to_have_count(1)
            expect(ui(".ev-row .ev-value").last).to_have_text("—")
            ui("#ev-query").fill("unknown metric 42")
            expect(ui(".ev-row")).to_have_count(0)
            ui("#ev-clear").click()
            expect(ui(".ev-row")).to_have_count(45)
            page.set_viewport_size({"width": 390, "height": 845})
            ui("#ev-query").fill("缓存")
            expect(ui('[data-code="C07"]')).to_be_visible()
            ui('[data-code="C07"] summary').click()
            shot("evals-mobile")
            assert ui("#evals").evaluate("el=>el.scrollWidth<=el.clientWidth")
            page.keyboard.press("Escape")
            for width in [320, 375, 390, 430, 770, 840, 910, 1024, 1440]:
                page.set_viewport_size({"width": width, "height": 845})
                assert page.locator("body").evaluate("el=>el.scrollWidth<=window.innerWidth")
                if width == 390:
                    shot("mobile")
            for mode in ["source", "mask", "split", "overlay"]:
                ui("#layers > summary").click()
                ui(f'[data-mode="{mode}"]').click()
                expect(ui(f'[data-mode="{mode}"]')).to_have_attribute("aria-pressed", "true")
            ui("#sheet-details > summary").click()
            ui('[data-tab="roads"]').click()
            expect(ui(".road")).to_have_count(17)
            ui("#sheet-details > summary").click()
            ui('[data-tab="trace"]').click()
            expect(ui(".trace")).to_be_hidden()
            ui(".trace-extra summary").first.click()
            expect(ui(".trace")).to_be_visible()
            ui("#back-checks").click()
            ui('[data-focus="0"]').click()
            expect(ui("#mapState")).to_have_text("Native pixels", timeout=30000)
            shot("junction")
            page.keyboard.press("b")
            expect(ui("#tools")).to_be_visible()
            expect(ui("#brush")).to_be_visible()
            page.keyboard.press("Escape")
            expect(ui("#brush")).to_be_hidden()
            expect(ui("#tools")).to_be_hidden()
            ui("#edit-toggle").click()
            ui('[data-tool="erase"]').click()
            box = ui("#map").bounding_box()
            x = box["x"] + box["width"] * 0.48
            y = box["y"] + box["height"] * 0.32
            page.mouse.click(x, y)
            expect(ui("#save")).to_be_visible()
            page.keyboard.press("Escape")
            expect(ui("#tools")).to_be_hidden()
            expect(ui("#save")).to_be_visible()
            ui("#edit-toggle").click()
            ui('[data-tool="erase"]').click()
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
            ui("#add-note").click()
            ui("#note").fill("Synthetic approval inside the test workspace.")
            expect(ui("#approve")).to_be_disabled()
            for check in ui("[data-ack]").all():
                expect(check).to_be_visible()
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


@pytest.mark.parametrize("local_web", ["alternate"], indirect=True)
def test_boundary_comparison_is_explicit(local_web):
    from playwright.sync_api import expect, sync_playwright

    url, store, job = local_web
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel=os.getenv("STREETOPS_BROWSER_CHANNEL", "chrome"), headless=True
        )
        try:
            page = browser.new_page(viewport=dict(width=1320, height=920))
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url)
            ui = page.locator
            expect(ui("#boundary")).to_be_enabled()
            ui("#layers > summary").click()
            ui("#boundary").click()
            expect(ui("#mapState")).to_contain_text("Ink center")
            expect(ui("#approve")).to_be_hidden()
            expect(ui("#save")).to_be_disabled()
            expect(ui('[data-tool="erase"]')).to_be_disabled()
            ui("#discard").click()
            expect(ui("#mapState")).to_contain_text("Inner bank")
            expect(ui("#save")).to_be_hidden()
            ui("#layers > summary").click()
            ui("#boundary").click()
            ui("#note").fill("Prefer ink center for fixture")
            ui("#save").click()
            ui("#confirm-yes").click()
            expect(ui("#version")).to_contain_text("Viewing v2")
            expect(ui("#boundary")).to_be_hidden()
            assert store.revision(job)["rev"] == 2
            assert store.decision(job) is None
            assert not errors and store.ledger()["requests"] == 0
        finally:
            browser.close()


@pytest.mark.parametrize("local_web", ["context"], indirect=True)
def test_show_inferred_spans_only_in_draft_overlay(local_web):
    from playwright.sync_api import expect, sync_playwright

    url, store, job = local_web
    before = store.revision(job)
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel=os.getenv("STREETOPS_BROWSER_CHANNEL", "chrome"), headless=True
        )
        try:
            page = browser.new_page(viewport=dict(width=1280, height=880))
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(url)
            ui = page.locator
            expect(ui("#nroads")).to_have_text("1")
            expect(ui("#mapState")).to_have_text("Preview")
            ui("#sheet-details > summary").click()
            ui('[data-tab="roads"]').click()
            expect(ui(".road")).to_contain_text("Inferred · junction")
            expect(ui("#inferred")).not_to_be_checked()
            magenta = """() => {
                const c=document.querySelector('#map')
                const p=c.getContext('2d').getImageData(0,0,c.width,c.height).data
                for(let i=0;i<p.length;i+=4)
                    if(p[i]===190 && p[i+1]===24 && p[i+2]===93) return true
                return false
            }"""
            assert not page.evaluate(magenta)
            ui("#inferred").check()
            page.wait_for_function(magenta, timeout=3000)
            ui("#inferred").blur()
            page.keyboard.down("Space")
            page.wait_for_function("() => !(" + magenta + ")()", timeout=3000)
            page.keyboard.up("Space")
            page.wait_for_function(magenta, timeout=3000)
            ui("#back-checks").click()
            page.wait_for_function("() => !(" + magenta + ")()", timeout=3000)
            assert not errors
        finally:
            browser.close()
    assert before == store.revision(job)


@pytest.mark.parametrize("local_web", ["self_review"], indirect=True)
def test_paid_visual_review_is_explicit_and_idempotent(local_web):
    from playwright.sync_api import expect, sync_playwright

    url, store, job = local_web
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel=os.getenv("STREETOPS_BROWSER_CHANNEL", "chrome"), headless=True
        )
        try:
            page = browser.new_page(viewport=dict(width=1320, height=900))
            page.set_default_timeout(7500)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url + "#" + job)
            ui = page.locator
            ui("#sheet-details summary").click()
            ui("#self-review").click()
            expect(ui("#confirm-body")).to_contain_text("$1.00")
            ui("#confirm-no").click()
            assert len(store.jobs()) == 1
            for _ in range(2):
                ui("#sheet-details summary").click()
                ui("#self-review").click()
                ui("#confirm-yes").click()
                expect(ui("#progress")).to_have_text("Waiting for a worker")
                assert len(store.jobs()) == 2
                assert store.jobs()[0]["mode"] == "self_review" and store.ledger()["requests"] == 0
                page.goto(url + "#" + job)
                page.reload()
                expect(ui("#self-review")).to_be_enabled()

            # No live worker or provider. Advance the waiting job into a real
            # delayed state, then verify both the operator view and the sheet.
            from streetops.scheduling import Temporary

            item = store.claim()
            assert item["mode"] == "self_review"
            store.pause_provider(item["id"], item["lease"], 300)
            store.fail(item["id"], item["lease"], "Stopped", temporary=Temporary("rate_limit"))
            page.goto(url + "#" + item["id"])
            page.reload()
            expect(ui("#progress")).to_have_text("Waiting to resume")
            expect(ui("#progress-body")).to_contain_text("Rate limit")
            ui("#budget").click()
            expect(ui("#dispatch")).to_contain_text("1 waiting · 1 deferred")
            expect(ui("#dispatch")).to_contain_text("Paused for")
            for width in (320, 920):
                page.set_viewport_size({"width": width, "height": 800})
                assert ui("#dispatch").evaluate("el=>el.scrollWidth<=el.clientWidth")
            assert store.ledger()["requests"] == 0
            assert not errors
        finally:
            browser.close()


@pytest.mark.parametrize("local_web", ["handoff"], indirect=True)
def test_held_candidate_is_a_temporary_outline_only_on_locate(local_web):
    from playwright.sync_api import expect, sync_playwright

    url, store, job = local_web
    before = store.revision(job)
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel=os.getenv("STREETOPS_BROWSER_CHANNEL", "chrome"), headless=True
        )
        try:
            page = browser.new_page(viewport=dict(width=1280, height=880))
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(url)
            expect(page.locator("#mapState")).to_have_text("Preview")
            risk = page.locator("article.risk").filter(has_text="Confirm the proposed street end.")
            expect(risk).to_have_count(1)
            orange = """() => {
              const c=document.querySelector('#map')
              const d=c.getContext('2d').getImageData(0,0,c.width,c.height).data
              for(let i=0;i<d.length;i+=4) if(d[i]===220 && d[i+1]===75 && d[i+2]===19) return true
              return false
            }"""
            assert not page.evaluate(orange)
            if not risk.locator("[data-focus]").is_visible():
                risk.locator("[data-open]").click()
            risk.locator("[data-focus]").click()
            page.wait_for_function(orange, timeout=4000)
            risk.locator("[data-focus]").blur()
            page.keyboard.down("Space")
            page.wait_for_function("() => !(" + orange + ")()", timeout=4000)
            page.keyboard.up("Space")
            page.wait_for_function(orange, timeout=4000)
            assert not errors
        finally:
            browser.close()
    assert store.revision(job) == before and store.decision(job) is None
