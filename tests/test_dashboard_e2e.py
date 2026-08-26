"""
End-to-end consistency check for the deployed dashboard.

Runs against the live URL rather than local static files, because the
failure it guards against is a CDN serving different cached ages of
cases.json and case_N.json to different sessions.

For each of the 10 cases, clicks the sidebar entry and asserts three
independently sourced values agree: the sidebar's node id and hybrid score,
the detail panel's score tile, and the wallet number the memo text quotes.
They come from separate fetches (cases.json, case_N.json, and the memo field
inside case_N.json), so agreement is a real check.

Skipped when playwright or the deployed site is not available.
"""
import re

import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
expect = playwright_sync.expect
sync_playwright = playwright_sync.sync_playwright

DASHBOARD_URL = "https://niv04-fraudgraph.static.hf.space/"
N_CASES = 10


@pytest.fixture(scope="module")
def page():
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch()
            pg = browser.new_page()
            pg.goto(DASHBOARD_URL, wait_until="networkidle", timeout=30_000)
        except Exception as exc:  # no browser installed, or the site is unreachable
            pytest.skip(f"dashboard not reachable from this environment: {exc}")
        yield pg
        browser.close()


@pytest.mark.parametrize("case_id", range(N_CASES))
def test_case_data_matches_across_sidebar_detail_and_memo(page, case_id):
    sidebar_item = page.locator(f"#case-item-{case_id}")

    sidebar_text = sidebar_item.inner_text()
    node_match = re.search(r"node (\d+)", sidebar_text)
    hybrid_match = re.search(r"hybrid ([\d.]+)", sidebar_text)
    assert node_match, f"case {case_id}: sidebar entry has no node id -- {sidebar_text!r}"
    assert hybrid_match, f"case {case_id}: sidebar entry has no hybrid score -- {sidebar_text!r}"
    sidebar_node = node_match.group(1)
    sidebar_hybrid = float(hybrid_match.group(1))

    sidebar_item.click()

    detail = page.locator("#detail")
    memo_locator = detail.locator(".memo")
    # The memo div from the PREVIOUS case is already visible before this
    # click -- to_be_visible() alone would pass instantly against stale
    # content. Wait for the memo to actually contain this case's own node
    # id, which only becomes true once the new case_N.json fetch resolves
    # and re-renders.
    expect(memo_locator).to_contain_text(sidebar_node, timeout=10_000)

    score_tiles = detail.locator(".score-tile .value")
    detail_hybrid = float(score_tiles.nth(0).inner_text())

    memo_text = memo_locator.inner_text()
    memo_match = re.search(r"[Ww]allet(?: [Cc]ase)? ?#(\d+)", memo_text)
    assert memo_match, f"case {case_id}: memo text has no quoted wallet number -- {memo_text[:200]!r}"
    memo_node = memo_match.group(1)

    assert sidebar_node == memo_node, (
        f"case {case_id}: sidebar shows node {sidebar_node} but memo quotes wallet #{memo_node} -- "
        "sidebar and detail panel are out of sync"
    )
    assert abs(sidebar_hybrid - detail_hybrid) < 0.01, (
        f"case {case_id}: sidebar hybrid score {sidebar_hybrid} does not match detail panel's "
        f"{detail_hybrid} -- sidebar and detail panel are out of sync"
    )
