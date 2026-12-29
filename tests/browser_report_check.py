"""Optional browser regression check for locally generated synthetic HTML reports."""

import argparse
from pathlib import Path


def check(browser, path, width, *, scripts=True):
    context = browser.new_context(
        viewport={"width": width, "height": 920},
        offline=True,
        color_scheme="dark" if width < 600 else "light",
        java_script_enabled=scripts,
    )
    source = path.resolve().as_uri()
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(type(e).__name__))
    page.on("console", lambda e: errors.append(e.type) if e.type == "error" else None)
    page.on("request", lambda r: errors.append("Unexpected request") if r.url != source else None)
    page.goto(source)
    page.set_default_timeout(5000)
    assert page.get_by_role("heading", level=1).count() == 1
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert page.evaluate("""() => [...document.querySelectorAll("a")].every(a =>
        a.getAttribute("href").startsWith("#") && !!document.getElementById(a.hash.slice(1)))""")
    assert not page.evaluate("window.injected")
    assert (
        page.locator("script").count() == 1
        and not page.locator("script[src], link, iframe, img, form").count()
    )
    groups = page.locator(".listing")
    assert (
        groups.count() == page.locator(".toolbar:visible").count()
        if scripts
        else not page.locator(".toolbar:visible").count()
    )
    for block in groups.all():
        rows = block.locator(".items > li")
        if scripts:
            search = block.get_by_role("searchbox")
            search.fill("nonexistent synthetic label 5596203")
            assert rows.first.is_hidden() and block.locator(".none").is_visible()
            assert block.locator(".filter-state").is_visible()
            block.get_by_role("button", name="Reset").click()
            assert not block.locator(".filter-state").is_visible()
            selector = block.get_by_role("combobox")
            selected = selector.select_option(index=1)[0]
            assert block.locator(".items > li:visible").evaluate_all(
                "(nodes, choice) => nodes.length>0 && nodes.every(n => n.dataset.kind === choice)",
                selected,
            )
            selector.select_option(index=0)
        first = rows.first
        assert first.is_visible()
        summary = first.locator(".item > summary")
        summary.focus()
        page.keyboard.press("Enter")
        assert first.locator(".expanded").is_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.keyboard.press("Enter")
        assert first.locator(".expanded").is_hidden()
    trace = page.locator(".links a").first
    if trace.count():
        parent = trace.locator("xpath=ancestor::details[contains(@class,'item')]").first
        parent.locator(":scope > summary").click()
        trace.click()
        assert page.locator(".evidence li:target").count() == 1
    page.emulate_media(media="print")
    assert page.locator("nav:visible,#print:visible,.toolbar:visible").count() == 0
    assert not errors, (path.name, errors)
    context.close()


def main():
    from playwright.sync_api import sync_playwright

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reports", type=Path, nargs="+")
    cli.add_argument(
        "--chromium", type=Path, help="local executable, otherwise the Playwright browser"
    )
    args = cli.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chromium)
        for record in args.reports:
            for width in [1280, 375]:
                check(browser, record, width)
            check(browser, record, 960, scripts=False)
            print(record.name, "verified", flush=True)
        browser.close()


if __name__ == "__main__":
    main()
