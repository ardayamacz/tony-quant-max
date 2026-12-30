"""Local-only Playwright check with a current dated snapshot containing candidates."""

from playwright.sync_api import sync_playwright
import json, sys, os

with sync_playwright() as p:
    b = p.chromium.launch(
        executable_path=os.environ.get("CHROMIUM", "/usr/bin/chromium"),
        args=["--no-sandbox", "--disable-dev-shm-usage"],
    )
    results = []
    for w, h in [(390, 844), (360, 800), (1280, 890)]:
        ctx = b.new_context(
            viewport=dict(width=w, height=h), is_mobile=w < 450, device_scale_factor=1
        )
        pg = ctx.new_page()
        pg.set_default_timeout(9000)
        pg.route(
            "**/*",
            lambda route: (
                route.continue_()
                if route.request.url.startswith("http://127.0.0.1")
                else route.abort()
            ),
        )
        pg.goto("http://127.0.0.1:8517")
        pg.locator(".qh-hero").wait_for(timeout=25000)
        pg.locator(".qh-daily table").wait_for()

        def verify(name):
            stats = pg.evaluate("""()=>{let a=document.querySelector('[data-testid=stMain]'),tbl=document.querySelector('.qh-daily table');
          return {version:document.querySelector('.qh-version')?.innerText, page:document.documentElement.scrollWidth,main:a.scrollWidth,table:tbl?[tbl.scrollWidth,tbl.clientWidth]:null,errors:document.querySelectorAll('[data-testid=stException]').length}}""")
            results.append([name, w, stats])
            print(results[-1], flush=True)
            assert stats["errors"] == 0 and stats["page"] == w and stats["main"] <= w
            if stats["table"]:
                assert stats["table"][0] <= stats["table"][1]
            if os.getenv("SCREENSHOTS"):
                pg.screenshot(
                    path=os.path.join(os.environ["SCREENSHOTS"], f"ui-{w}-{name}.png")
                )

        nav = pg.locator(".st-key-xt_navigation")
        pg.get_by_text("Hisseleri incele", exact=True).wait_for()
        verify("home")
        assert pg.locator(".st-key-xt_radar_open").count() == 1
        assert pg.locator(".qh-daily table").count() == 1
        scored = "Puan / 100" in pg.locator(".qh-daily thead").inner_text()
        if pg.locator(".qh-daily table tbody tr").count() <= 5:
            btn = pg.locator(".st-key-xt_radar_open button").bounding_box()
            assert btn["y"] + btn["height"] <= h, btn
        picker = pg.locator(".st-key-qh_period")
        for label, name in [("Haftalık", "weekly"), ("Aylık", "monthly")]:
            picker.get_by_text(label, exact=True).click()
            pg.locator(f'.qh-period[data-period="{label}"]').wait_for(timeout=10000)
            pg.wait_for_timeout(300)
            header = pg.locator(f'.qh-period[data-period="{label}"]')
            assert "SHADOW / ARAŞTIRMA" in header.inner_text()
            assert ("EMA 5/20" if name == "weekly" else "EMA 20/50") in header.inner_text()
            verify(name)
        picker.get_by_text("Günlük", exact=True).click()
        pg.locator(".qh-daily").wait_for(timeout=10000)
        pg.get_by_text("Hisseleri incele", exact=True).click()
        score = pg.locator(".qh-pick .qh-score")
        if scored:
            score.wait_for()
            assert score.evaluate("e => parseFloat(getComputedStyle(e).fontSize)") >= 18
        pg.get_by_text("Detaylar ve CSV", exact=True).wait_for()
        pg.locator(".st-key-qh_topic [role=combobox]").first.wait_for()
        pg.wait_for_timeout(650)
        verify("radar")
        details = pg.get_by_text("Detaylar ve CSV", exact=True)
        details.click()
        pg.get_by_text("Tüm taramayı indir", exact=True).wait_for()
        details.click()
        pg.locator(".st-key-qh_topic [role=combobox]").first.click(timeout=6000)
        pg.get_by_text("Grafik ve göstergeler", exact=True).last.click(timeout=10000)
        pg.locator(".js-plotly-plot").first.wait_for(timeout=20000)
        pg.locator(".js-plotly-plot").first.scroll_into_view_if_needed()
        pg.wait_for_timeout(650)
        verify("chart")
        for menu, selector, name in [
            ("Sonuçlar", ".st-key-qh_folio", "account"),
            ("Diğer", ".st-key-qh_research", "research"),
        ]:
            nav.get_by_text(menu, exact=True).click()
            pg.locator(selector).wait_for()
            pg.wait_for_timeout(450)
            table = pg.locator('[data-testid="stDataFrame"]:visible').first
            if table.count():
                table.hover()
                pg.wait_for_timeout(350)
                toolbar = pg.locator('[data-testid="stElementToolbar"]:visible')
                assert toolbar.count() == 0
            verify(name)
        pg.locator(".st-key-xt_more [role=combobox]").first.click()
        pg.get_by_text("Veri durumu ve hatalar", exact=True).last.click()
        pg.get_by_text("Veri kontrolleri", exact=True).first.wait_for()
        pg.wait_for_timeout(400)
        verify("system")
        ctx.close()
    b.close()
    with open(sys.argv[1], "x") as f:
        json.dump(results, f)
