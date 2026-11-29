import os
from typing import Final

from litellm.integrations.opentelemetry import OpenTelemetry, OpenTelemetryConfig


class LensLogger(OpenTelemetry):
    def __init__(self) -> None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        url: Final = os.getenv("LENS_URL", "").rstrip("/")
        key: Final = os.getenv("LENS_TRACING_KEY")
        if not url or not key:
            raise ValueError("Set LENS_URL and LENS_TRACING_KEY to use the Lens callback")
        endpoint: Final = f"{url.removesuffix('/v1/traces')}/v1/traces"
        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # Legacy base has untyped optional kwargs.
            config=OpenTelemetryConfig(
                exporter=OTLPSpanExporter(endpoint=endpoint, headers={"Authorization": f"Bearer {key}"}),
                skip_set_global=True,
            ),
            callback_name="lens",
        )

    def _init_otel_logger_on_litellm_proxy(self) -> None:
        return None
