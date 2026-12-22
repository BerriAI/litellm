"""Vantage API destination for Focus export."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterator, Mapping
from typing import Final

from litellm._logging import verbose_logger
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,
    httpxSpecialProvider,
)

from .base import FocusDestination, FocusTimeWindow

# Vantage enforces a 10,000-row / 2 MB limit per upload.
VANTAGE_MAX_ROWS_PER_UPLOAD: Final = 10_000
VANTAGE_MAX_BYTES_PER_UPLOAD: Final = 2 * 1024 * 1024  # 2 MB

# Columns that Vantage actually supports for custom provider CSV uploads.
# See: https://docs.vantage.sh/connecting_custom_providers
# Columns not in this set are silently dropped before upload so Vantage
# does not reject the file.
VANTAGE_SUPPORTED_COLUMNS: Final = {
    # Required
    "ChargeCategory",
    "ChargePeriodStart",
    "BilledCost",
    "ServiceName",
    # Optional
    "BillingCurrency",
    "BillingAccountId",
    "BillingAccountName",
    "ChargePeriodEnd",
    "ChargeDescription",
    "ChargeFrequency",
    "ConsumedQuantity",
    "ConsumedUnit",
    "ContractedCost",
    "EffectiveCost",
    "ListCost",
    "RegionId",
    "RegionName",
    "ResourceId",
    "ResourceName",
    "ResourceType",
    "ServiceCategory",
    "ServiceSubcategory",
    "SubAccountId",
    "SubAccountName",
    "Tags",
}


def _strip_unsupported_columns(csv_bytes: bytes) -> bytes:
    """Remove CSV columns not in VANTAGE_SUPPORTED_COLUMNS.

    Parses the header row, identifies column indices to keep, and
    rebuilds the CSV with only those columns.
    """
    lines: Final = csv_bytes.split(b"\n")
    if not lines:
        return csv_bytes

    header_cols: Final = lines[0].decode("utf-8").split(",")
    keep_indices: Final = [i for i, col in enumerate(header_cols) if col.strip('"') in VANTAGE_SUPPORTED_COLUMNS]

    # If all columns are supported, return as-is
    if len(keep_indices) == len(header_cols):
        return csv_bytes

    dropped: Final = [col for i, col in enumerate(header_cols) if i not in keep_indices]
    verbose_logger.debug("Vantage destination: dropping unsupported columns: %s", dropped)

    output: Final = io.StringIO()
    writer: Final = csv.writer(output)
    reader: Final = csv.reader(io.StringIO(csv_bytes.decode("utf-8")))
    for row in reader:
        if not row:
            continue
        writer.writerow([row[i] for i in keep_indices])

    return output.getvalue().encode("utf-8")


def _split_csv(csv_bytes: bytes) -> Iterator[bytes]:
    """Yield CSVs that each repeat the header and stay within the Vantage row and size limits.

    A row that exceeds the size limit on its own cannot be split further and is skipped with a warning.
    """
    header, *lines = csv_bytes.split(b"\n")
    empty_size: Final = len(header) + 1
    batch: list[bytes] = []
    batch_size = empty_size
    for line in lines:
        if not line.strip():
            continue
        line_size = len(line) + 1
        if empty_size + line_size > VANTAGE_MAX_BYTES_PER_UPLOAD:
            verbose_logger.warning("Vantage destination: skipping oversized row (%d bytes)", line_size)
            continue
        if batch and (
            len(batch) == VANTAGE_MAX_ROWS_PER_UPLOAD or batch_size + line_size > VANTAGE_MAX_BYTES_PER_UPLOAD
        ):
            yield b"\n".join((header, *batch, b""))
            batch, batch_size = [], empty_size
        batch.append(line)
        batch_size += line_size
    if batch:
        yield b"\n".join((header, *batch, b""))


class FocusVantageDestination(FocusDestination):
    """Upload FOCUS CSV exports to the Vantage cost-import API."""

    def __init__(
        self,
        *,
        prefix: str,
        config: Mapping[str, object] | None = None,
    ) -> None:
        config = config or {}
        api_key: Final = config.get("api_key")
        integration_token: Final = config.get("integration_token")
        if not api_key:
            raise ValueError(
                "api_key must be provided for Vantage destination "
                "(set VANTAGE_API_KEY env var or pass in destination_config)"
            )
        if not integration_token:
            raise ValueError(
                "integration_token must be provided for Vantage destination "
                "(set VANTAGE_INTEGRATION_TOKEN env var or pass in destination_config)"
            )
        self.api_key = api_key
        self.integration_token = integration_token
        self.base_url = config.get("base_url", "https://api.vantage.sh")
        self.prefix = prefix

    async def deliver(
        self,
        *,
        content: bytes,
        time_window: FocusTimeWindow,
        filename: str,
    ) -> None:
        """Upload CSV content to the Vantage API, batching if needed."""
        if not content:
            verbose_logger.debug("Vantage destination: empty content, skipping upload")
            return

        # Strip columns that Vantage does not support to avoid silent
        # rejection (e.g. InvoiceIssuerName, ProviderName, PublisherName).
        content = _strip_unsupported_columns(content)

        client: Final = get_async_httpx_client(
            llm_provider=httpxSpecialProvider.LoggingCallback,
        )

        # Check both size and row-count limits before single-shot upload
        lines: Final = content.split(b"\n")
        data_line_count: Final = sum(1 for line in lines[1:] if line.strip())
        within_limits = len(content) <= VANTAGE_MAX_BYTES_PER_UPLOAD and data_line_count <= VANTAGE_MAX_ROWS_PER_UPLOAD
        if within_limits:
            await self._upload_csv(client, content, filename)
            return

        # Otherwise split into batches respecting both limits
        await self._upload_batched(client, content, filename)

    async def _upload_csv(self, client: AsyncHTTPHandler, csv_bytes: bytes, filename: str) -> None:
        url: Final = f"{self.base_url}/v2/integrations/{self.integration_token}/costs.csv"
        headers: Final = {
            "Authorization": f"Bearer {self.api_key}",
        }

        await client.post(
            url,
            headers=headers,
            files={"csv": (filename, csv_bytes, "text/csv")},
        )

        verbose_logger.debug(
            "Vantage destination: uploaded %d bytes (%s)",
            len(csv_bytes),
            filename,
        )

    async def _upload_batched(self, client: AsyncHTTPHandler, csv_bytes: bytes, filename: str) -> None:
        """Split the CSV into batches and upload each.

        The first batch keeps the plain filename, so a file that outgrows one upload still replaces its
        earlier, smaller version.

        Continues uploading remaining batches even if one fails, then raises
        the first error encountered so callers know the export was partial.
        """
        first_error: Exception | None = None
        for batch_num, batch_csv in enumerate(_split_csv(csv_bytes)):
            batch_filename = f"{filename}.part{batch_num}" if batch_num else filename
            try:
                await self._upload_csv(client, batch_csv, batch_filename)
            except Exception as e:
                verbose_logger.error("Vantage destination: batch %s failed: %s", batch_filename, e)
                if first_error is None:
                    first_error = e

        if first_error is not None:
            raise first_error
