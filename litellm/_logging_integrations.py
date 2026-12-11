"""The one place that loads logging integrations. `INTEGRATION_ATTRIBUTES` says which module holds each name, and
the module is imported the first time the name is read, as in `_integrations.LangFuseLogger`."""

import importlib
import sys
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from litellm._lazy_imports import BoundAttributes

if TYPE_CHECKING:
    from litellm.integrations.agentops import AgentOps as AgentOps
    from litellm.integrations.anthropic_cache_control_hook import AnthropicCacheControlHook as AnthropicCacheControlHook
    from litellm.integrations.argilla import ArgillaLogger as ArgillaLogger
    from litellm.integrations.arize.arize import ArizeLogger as ArizeLogger
    from litellm.integrations.arize.arize_phoenix import ArizePhoenixLogger as ArizePhoenixLogger
    from litellm.integrations.athina import AthinaLogger as AthinaLogger
    from litellm.integrations.azure_sentinel.azure_sentinel import AzureSentinelLogger as AzureSentinelLogger
    from litellm.integrations.azure_storage.azure_storage import AzureBlobStorageLogger as AzureBlobStorageLogger
    from litellm.integrations.clickhouse.clickhouse_spend_logger import ClickHouseSpendLogger as ClickHouseSpendLogger
    from litellm.integrations.datadog.datadog import DataDogLogger as DataDogLogger
    from litellm.integrations.datadog.datadog_llm_obs import DataDogLLMObsLogger as DataDogLLMObsLogger
    from litellm.integrations.datadog.datadog_metrics import DatadogMetricsLogger as DatadogMetricsLogger
    from litellm.integrations.deepeval.deepeval import DeepEvalLogger as DeepEvalLogger
    from litellm.integrations.dotprompt import DotpromptManager as DotpromptManager
    from litellm.integrations.dynamodb import DyanmoDBLogger as DyanmoDBLogger
    from litellm.integrations.galileo import GalileoObserve as GalileoObserve
    from litellm.integrations.gcs_bucket.gcs_bucket import GCSBucketLogger as GCSBucketLogger
    from litellm.integrations.gcs_pubsub.pub_sub import GcsPubSubLogger as GcsPubSubLogger
    from litellm.integrations.greenscale import GreenscaleLogger as GreenscaleLogger
    from litellm.integrations.helicone import HeliconeLogger as HeliconeLogger
    from litellm.integrations.humanloop import HumanloopLogger as HumanloopLogger
    from litellm.integrations.lago import LagoLogger as LagoLogger
    from litellm.integrations.langfuse.langfuse import LangFuseLogger as LangFuseLogger
    from litellm.integrations.langfuse.langfuse_handler import LangFuseHandler as LangFuseHandler
    from litellm.integrations.langfuse.langfuse_prompt_management import (
        LangfusePromptManagement as LangfusePromptManagement,
    )
    from litellm.integrations.langsmith import LangsmithLogger as LangsmithLogger
    from litellm.integrations.langtrace import langtrace_trace_endpoint as langtrace_trace_endpoint
    from litellm.integrations.litellm_agent import LiteLLMAgentModelResolver as LiteLLMAgentModelResolver
    from litellm.integrations.literal_ai import LiteralAILogger as LiteralAILogger
    from litellm.integrations.logfire_logger import LogfireLevel as LogfireLevel
    from litellm.integrations.logfire_logger import LogfireLogger as LogfireLogger
    from litellm.integrations.lunary import LunaryLogger as LunaryLogger
    from litellm.integrations.mlflow import MlflowLogger as MlflowLogger
    from litellm.integrations.newrelic import NewRelicLogger as NewRelicLogger
    from litellm.integrations.openmeter import OpenMeterLogger as OpenMeterLogger
    from litellm.integrations.opik.opik import OpikLogger as OpikLogger
    from litellm.integrations.pointfive import PointFiveLogger as PointFiveLogger
    from litellm.integrations.posthog import PostHogLogger as PostHogLogger
    from litellm.integrations.prompt_layer import PromptLayerLogger as PromptLayerLogger
    from litellm.integrations.s3 import S3Logger as S3Logger
    from litellm.integrations.sqs import SQSLogger as SQSLogger
    from litellm.integrations.supabase import Supabase as Supabase
    from litellm.integrations.traceloop import TraceloopLogger as TraceloopLogger
    from litellm.integrations.zerobus import ZerobusLogger as ZerobusLogger


INTEGRATION_ATTRIBUTES: Final[Mapping[str, tuple[str, str]]] = MappingProxyType(
    {
        "AgentOps": ("litellm.integrations.agentops", "AgentOps"),
        "AnthropicCacheControlHook": ("litellm.integrations.anthropic_cache_control_hook", "AnthropicCacheControlHook"),
        "ArgillaLogger": ("litellm.integrations.argilla", "ArgillaLogger"),
        "ArizeLogger": ("litellm.integrations.arize.arize", "ArizeLogger"),
        "ArizePhoenixLogger": ("litellm.integrations.arize.arize_phoenix", "ArizePhoenixLogger"),
        "AthinaLogger": ("litellm.integrations.athina", "AthinaLogger"),
        "AzureBlobStorageLogger": ("litellm.integrations.azure_storage.azure_storage", "AzureBlobStorageLogger"),
        "AzureSentinelLogger": ("litellm.integrations.azure_sentinel.azure_sentinel", "AzureSentinelLogger"),
        "ClickHouseSpendLogger": ("litellm.integrations.clickhouse.clickhouse_spend_logger", "ClickHouseSpendLogger"),
        "DataDogLLMObsLogger": ("litellm.integrations.datadog.datadog_llm_obs", "DataDogLLMObsLogger"),
        "DataDogLogger": ("litellm.integrations.datadog.datadog", "DataDogLogger"),
        "DatadogMetricsLogger": ("litellm.integrations.datadog.datadog_metrics", "DatadogMetricsLogger"),
        "DeepEvalLogger": ("litellm.integrations.deepeval.deepeval", "DeepEvalLogger"),
        "DotpromptManager": ("litellm.integrations.dotprompt", "DotpromptManager"),
        "DyanmoDBLogger": ("litellm.integrations.dynamodb", "DyanmoDBLogger"),
        "GCSBucketLogger": ("litellm.integrations.gcs_bucket.gcs_bucket", "GCSBucketLogger"),
        "GalileoObserve": ("litellm.integrations.galileo", "GalileoObserve"),
        "GcsPubSubLogger": ("litellm.integrations.gcs_pubsub.pub_sub", "GcsPubSubLogger"),
        "GreenscaleLogger": ("litellm.integrations.greenscale", "GreenscaleLogger"),
        "HeliconeLogger": ("litellm.integrations.helicone", "HeliconeLogger"),
        "HumanloopLogger": ("litellm.integrations.humanloop", "HumanloopLogger"),
        "LagoLogger": ("litellm.integrations.lago", "LagoLogger"),
        "LangFuseHandler": ("litellm.integrations.langfuse.langfuse_handler", "LangFuseHandler"),
        "LangFuseLogger": ("litellm.integrations.langfuse.langfuse", "LangFuseLogger"),
        "LangfusePromptManagement": (
            "litellm.integrations.langfuse.langfuse_prompt_management",
            "LangfusePromptManagement",
        ),
        "LangsmithLogger": ("litellm.integrations.langsmith", "LangsmithLogger"),
        "LiteLLMAgentModelResolver": ("litellm.integrations.litellm_agent", "LiteLLMAgentModelResolver"),
        "LiteralAILogger": ("litellm.integrations.literal_ai", "LiteralAILogger"),
        "LogfireLevel": ("litellm.integrations.logfire_logger", "LogfireLevel"),
        "LogfireLogger": ("litellm.integrations.logfire_logger", "LogfireLogger"),
        "LunaryLogger": ("litellm.integrations.lunary", "LunaryLogger"),
        "MlflowLogger": ("litellm.integrations.mlflow", "MlflowLogger"),
        "NewRelicLogger": ("litellm.integrations.newrelic", "NewRelicLogger"),
        "OpenMeterLogger": ("litellm.integrations.openmeter", "OpenMeterLogger"),
        "OpikLogger": ("litellm.integrations.opik.opik", "OpikLogger"),
        "PointFiveLogger": ("litellm.integrations.pointfive", "PointFiveLogger"),
        "PostHogLogger": ("litellm.integrations.posthog", "PostHogLogger"),
        "PromptLayerLogger": ("litellm.integrations.prompt_layer", "PromptLayerLogger"),
        "S3Logger": ("litellm.integrations.s3", "S3Logger"),
        "SQSLogger": ("litellm.integrations.sqs", "SQSLogger"),
        "Supabase": ("litellm.integrations.supabase", "Supabase"),
        "TraceloopLogger": ("litellm.integrations.traceloop", "TraceloopLogger"),
        "ZerobusLogger": ("litellm.integrations.zerobus", "ZerobusLogger"),
        "langtrace_trace_endpoint": ("litellm.integrations.langtrace", "langtrace_trace_endpoint"),
    }
)


def __getattr__(name: str) -> object:
    location: Final = INTEGRATION_ATTRIBUTES.get(name)
    if location is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attribute = location
    value: Final[object] = getattr(importlib.import_module(module_path), attribute)
    setattr(sys.modules[__name__], name, value)
    return value


class BoundIntegrations(BoundAttributes):
    __slots__ = ()

    def __init__(self, module_name: str) -> None:
        super().__init__(module_name, __name__)


def integration_attribute(name: str) -> object:
    """A module's `__getattr__` that keeps the integration names it reads through here importable from it."""
    if name in INTEGRATION_ATTRIBUTES:
        return __getattr__(name)
    raise AttributeError(name)
