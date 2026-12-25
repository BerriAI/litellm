from typing import TypedDict


class DatadogFOCUSCostEntry(TypedDict):
    """
    Represents a single cost line item in the FOCUS format.
    Ref: https://focus.finops.org/#specification
    """

    ProviderName: str
    ChargeDescription: str
    ChargePeriodStart: str
    ChargePeriodEnd: str
    BilledCost: float
    BillingCurrency: str
    Tags: dict[str, str] | None
