"""Four distinct, read-only MCP servers. Each is started in its own process."""

import math
import sys
from datetime import datetime, timedelta, timezone

from catalog import PREFIX, PRODUCTS, ROLES, SITES
from mcp.server.mcpserver import MCPServer

role = sys.argv[1]
mcp = MCPServer(PREFIX + ROLES[role][2], log_level="ERROR")

if role == "stock":

    @mcp.tool()
    def available_stock(sku: str) -> dict:
        """Read physical units currently available by depot."""
        levels = PRODUCTS[sku][4]
        return {"depots": dict(zip(SITES, levels)), "available": sum(levels)}

    @mcp.tool()
    def allocate_units(sku: str, quantity: int) -> dict:
        """Calculate a largest-depot-first fulfillment plan without reserving units."""
        left, plan = quantity, {}
        for place, available in sorted(zip(SITES, PRODUCTS[sku][4]), key=lambda row: -row[1]):
            if left > 0:
                plan[place] = min(left, available)
                left -= plan[place]
        return {"allocation": plan, "unfilled": left}

elif role == "freight":

    @mcp.tool()
    def pack_order(sku: str, quantity: int) -> dict:
        """Estimate packed weight and carton count from the item specification."""
        kg = PRODUCTS[sku][3]
        cartons = math.ceil(quantity / int(12 / kg))
        return {"cartons": cartons, "kg": round(kg * quantity + cartons * 0.4, 2)}

    @mcp.tool()
    def compare_rates(cartons: int, kg: float, days: int) -> dict:
        """Compute quotes by carrier and requested arrival window using demo tariffs."""
        today = datetime.now(timezone.utc).date()
        quotes = [
            {
                "service": name,
                "days": eta,
                "usd": round(cartons * fee + kg * rate, 2),
                "arrival": str(today + timedelta(days=eta)),
            }
            for name, eta, fee, rate in [("Ground", 5, 3, 1.1), ("Priority", 3, 5, 1.9), ("Express", 1, 9, 3.4)]
        ]
        return {"quotes": quotes, "best": min((q for q in quotes if q["days"] <= days), key=lambda q: q["usd"])}

elif role == "margin":

    @mcp.tool()
    def unit_economics(sku: str) -> dict:
        """Fetch price, landed unit cost, payment fee and required margin."""
        _, price, cost, *_, fee = PRODUCTS[sku]
        return {"unit_usd": price, "landed_usd": cost, "fee_pct": round(fee * 100), "floor_pct": 30}

    @mcp.tool()
    def evaluate_discount(sku: str, quantity: int, discount: int) -> dict:
        """Compute contribution and the largest integer discount meeting the margin floor."""
        _, price, cost, *_, fee = PRODUCTS[sku]
        sales = price * quantity * (1 - discount / 100)
        gross = sales * (1 - fee) - cost * quantity
        return {
            "revenue_usd": round(sales, 2),
            "contribution_usd": round(gross, 2),
            "margin_pct": round(100 * gross / sales, 2),
            "max_discount_pct": math.floor(100 * (1 - cost / (price * (0.7 - fee)))),
        }
else:

    @mcp.tool()
    def demand_forecast(sku: str, quantity: int) -> dict:
        """Calculate projected net units and order coverage after releasing the order."""
        _, _, _, _, levels, daily, lead, _ = PRODUCTS[sku]
        return {
            "net_units": sum(levels) - quantity,
            "daily_units": daily,
            "lead_days": lead,
            "days_left": round(max(0, sum(levels) - quantity) / daily, 1),
        }

    @mcp.tool()
    def size_reorder(net_units: int, daily_units: int, lead_days: int) -> dict:
        """Include a three-day reserve and round up to a case of twelve."""
        target = daily_units * (lead_days + 3)
        return {
            "target": target,
            "reserve": 3 * daily_units,
            "units": max(0, math.ceil((target - net_units) / 12)) * 12,
        }


if __name__ == "__main__":
    mcp.run(transport="stdio")
