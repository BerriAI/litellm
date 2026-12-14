"""Check one known cloud agent through the deployed dashboard and proxy."""

import logging
import os
from datetime import datetime, timezone

from playwright.sync_api import Page, expect, sync_playwright
from pydantic import BaseModel


class Agent(BaseModel):
    id: str
    name: str


class Inventory(BaseModel):
    active_scan: str
    published_at: str
    agents: tuple[Agent, ...]
    stale: bool
    enabled: bool
    retired: bool
    last_error: str | None


class Snapshot(BaseModel):
    inventory: Inventory
    database_backed: bool
    database_empty: bool | None
    registered: int


def check(page: Page) -> None:
    gateway = os.environ["DISCOVERY_UI_URL"].rstrip("/")
    expected = os.environ["DISCOVERY_EXPECTED_ID"]
    for suffix in ("", "/"):
        page.goto(gateway + "/ui/agents/discovery" + suffix)
        expect(page.locator("#home")).to_have_attribute("href", gateway + "/ui/")
        expect(page.locator("#registry")).to_have_attribute("href", gateway + "/ui/agents/")
        expect(page.locator("#discovery")).to_have_attribute("href", gateway + "/ui/agents/discovery/")
    expect(page.locator("#destination")).to_have_text(os.environ["DISCOVERY_EXPECTED_BACKEND"].rstrip("/") + "/")
    page.locator("#key").fill(os.environ["LITELLM_MASTER_KEY"])
    with page.expect_response(lambda r: "/v1/agents/discovery/inventory?" in r.url) as response:
        page.get_by_role("button", name="Open inventory").click()
    assert response.value.status == 200
    assert response.value.headers["cache-control"] == "no-store"
    snapshot = Snapshot.model_validate_json(response.value.body())
    inventory = snapshot.inventory
    assert inventory.active_scan
    published = datetime.fromisoformat(inventory.published_at).astimezone(timezone.utc)
    expect(page.locator("#updated")).to_contain_text(published.strftime("%Y-%m-%d %H:%M:%S UTC"))
    rows = page.locator("#rows tr")
    expect(rows).to_have_count(len(inventory.agents))
    assert rows.count() > 0
    index = next(i for i, row in enumerate(inventory.agents) if row.id == expected)
    row = rows.nth(index)
    expect(row.locator(".name")).to_have_text(inventory.agents[index].name)
    page.set_viewport_size({"width": 360, "height": 800})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert page.locator("#list").evaluate("table => table.scrollWidth > table.clientWidth")
    trigger = row.get_by_role("button", name="View details")
    trigger.press("Enter")
    dialog = page.locator("#detail")
    expect(dialog).to_be_visible()
    assert dialog.evaluate("""dialog => {
        const bounds = dialog.getBoundingClientRect();
        const scrollable = ["auto", "scroll"].includes(getComputedStyle(dialog).overflowY);
        return bounds.left >= 0 && bounds.right <= innerWidth &&
            dialog.scrollWidth <= dialog.clientWidth &&
            (dialog.scrollHeight <= dialog.clientHeight || scrollable);
    }""")
    title = dialog.locator("#agent-name")
    expect(title).to_have_text(inventory.agents[index].name)
    resource = dialog.locator("#facts").get_by_text(expected, exact=True)
    expect(resource).to_have_count(1)
    for field in (title, dialog.locator("#facts"), resource):
        expect(field).to_be_visible()
        assert field.evaluate(
            "element => element.scrollWidth <= element.clientWidth && element.scrollHeight <= element.clientHeight"
        ), "The resource name or ID is clipped inside the dialog"
    absent = (
        snapshot.database_backed
        and snapshot.database_empty is True
        and snapshot.registered == 0
        and inventory.stale is False
        and inventory.enabled
        and not inventory.retired
        and not inventory.last_error
    )
    expect(page.locator("#detail-status")).to_have_text("Ungoverned in this database" if absent else "Unknown")
    expect(page.locator("#explain")).to_contain_text("Other gateways" if absent else "local count cannot establish")
    page.get_by_role("button", name="Close", exact=True).click()
    expect(trigger).to_be_focused()
    page.locator("#lock").click()
    expect(page.locator("#login")).to_be_visible()
    expect(page.locator("#key")).to_have_value("")
    logging.getLogger(__name__).info("Matched the resource ID, route status and locked the dashboard")


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"))
        try:
            check(browser.new_page())
        finally:
            browser.close()
