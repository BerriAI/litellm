from typing import Annotated, TypeAlias

from pydantic import Field

Price: TypeAlias = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
"""USD for one unit of what the key counts."""

Multiplier: TypeAlias = Annotated[float, Field(strict=True, ge=1, allow_inf_nan=False)]
"""A factor on a call's token costs, never below 1."""

DiscountMultiplier: TypeAlias = Annotated[float, Field(strict=True, gt=0, le=1, allow_inf_nan=False)]
"""A factor that lowers a call's token costs, above 0 and never above 1."""
