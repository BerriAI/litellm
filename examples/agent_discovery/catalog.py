"""Products are synthetic. Quantities, fees and decisions are computed for each run."""

PRODUCTS = {
    "AT-42": ("Atlas daypack", 89, 46, 1.20, [28, 11, 9], 8, 6, 0.03),
    "TN-18": ("Tundra flask", 32, 14, 0.48, [63, 34, 27], 9, 3, 0.06),
    "NL-07": ("Northlight lamp", 45, 26, 0.72, [4, 5, 2], 5, 8, 0.05),
}
ROLES = {
    "stock": (
        "Stock planner",
        "Check fulfillment capacity and split a shipment across depots.",
        "warehouse",
        "Can we fill the order today?",
    ),
    "freight": (
        "Freight advisor",
        "Compare carrier quotes and find the lowest on-time rate.",
        "shipping",
        "Which carrier meets the deadline?",
    ),
    "margin": (
        "Margin analyst",
        "Check unit economics against the gross margin floor.",
        "pricing",
        "What’s the safest discount?",
    ),
    "supply": (
        "Supply planner",
        "Forecast stock coverage and size a replenishment order.",
        "purchasing",
        "How much stock should we reorder?",
    ),
}
PREFIX = "shrey-demo-"
SITES = ["Oakland", "Denver", "Reno"]


def card(role, endpoint):
    return {
        "name": PREFIX + role,
        "description": ROLES[role][1],
        "version": "1.0.0",
        "protocolVersion": "0.3.0",
        "url": endpoint,
        "capabilities": {"streaming": False},
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
        "skills": [{"id": role, "name": ROLES[role][0], "description": ROLES[role][1], "tags": [role]}],
    }
