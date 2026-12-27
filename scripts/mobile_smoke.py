"""Local-only Playwright check on 9.9.0 with a current dated snapshot containing candidates."""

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
        pg.route(
            "**/*",
            lambda route: (
                route.continue_()
                if route.request.url.startswith("http://127.0.0.1")
                else route.abort()
            ),
        )
        pg.goto("http://127.0.0.1:8517")
        pg.locator(".qh-desk").wait_for(timeout=25000)
        pg.locator(".qh-table").wait_for()

        def verify(name):
            stats = pg.evaluate("""()=>{let a=document.querySelector('[data-testid=stMain]'),tbl=document.querySelector('.qh-table');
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

        verify("home")
        pg.get_by_text("Rejim, giriş ve model sonuçları", exact=True).first.click()
        pg.get_by_text("Seçim, giriş ve risk denetimi", exact=True).first.wait_for(
            timeout=12000
        )
        pg.get_by_text("Risk kontrolleri ve geçişler", exact=True).first.wait_for()
        pg.wait_for_timeout(850)
        verify("desk")
        pg.get_by_text("Radar", exact=True).first.click()
        pg.wait_for_timeout(1400)
        pg.locator(".st-key-qh_topic").wait_for()
        pg.locator(".st-key-qh_topic [role=combobox]").first.click(timeout=6000)
        pg.get_by_text("Grafik ve göstergeler", exact=True).last.click(timeout=10000)
        pg.locator(".js-plotly-plot").first.wait_for(timeout=20000)
        pg.locator(".js-plotly-plot").first.scroll_into_view_if_needed()
        pg.wait_for_timeout(650)
        verify("chart")
        ctx.close()
    b.close()
    with open(sys.argv[1], "x") as f:
        json.dump(results, f)
