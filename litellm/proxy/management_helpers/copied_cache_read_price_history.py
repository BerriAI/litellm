"""Each cache_read_input_token_cost a long-context cost map name listed on main to edf09d7bf3c and in v1.87-v1.115"""

from types import MappingProxyType
from typing import Final

LISTED_SHORT_PROMPT_CACHE_READ_PRICES: Final = MappingProxyType(
    {
        "anthropic.claude-haiku-5-5": frozenset((1e-08,)),
        "anthropic.claude-sonnet-4-20250514-v1:0": frozenset((3e-07,)),
        "anthropic.claude-sonnet-4-5-20250929-v1:0": frozenset(
            (
                3e-07,
                3.3e-07,
            )
        ),
        "anthropic_google_cloud/claude-haiku-5-5": frozenset((1e-08,)),
        "anthropic_google_cloud/claude-haiku-latest": frozenset((1e-08,)),
        "apac.anthropic.claude-haiku-5-5": frozenset((1.1e-08,)),
        "apac.anthropic.claude-sonnet-4-20250514-v1:0": frozenset((3e-07,)),
        "au.anthropic.claude-haiku-5-5": frozenset((1.1e-08,)),
        "au.anthropic.claude-sonnet-4-5-20250929-v1:0": frozenset((3.3e-07,)),
        "azure/apac/gpt-6.1-sol": frozenset((1.2e-07,)),
        "azure/apac/gpt-6.1-terra": frozenset((6e-08,)),
        "azure/apac/gpt-6.2-astra": frozenset((4.8e-07,)),
        "azure/apac/gpt-6.2-sol": frozenset((1.2e-07,)),
        "azure/apac/gpt-6.3-astra": frozenset(
            (
                4.4e-07,
                4.8e-07,
            )
        ),
        "azure/eu/gpt-5.4": frozenset(
            (
                2.75e-07,
                2.8e-07,
            )
        ),
        "azure/eu/gpt-5.4-2026-03-05": frozenset(
            (
                2.75e-07,
                2.8e-07,
            )
        ),
        "azure/eu/gpt-5.5": frozenset((5.5e-07,)),
        "azure/eu/gpt-5.5-2026-04-23": frozenset((5.5e-07,)),
        "azure/eu/gpt-5.5-2026-04-24": frozenset((5.5e-07,)),
        "azure/eu/gpt-5.6": frozenset(
            (
                4.4e-07,
                5.5e-07,
            )
        ),
        "azure/eu/gpt-5.6-luna": frozenset(
            (
                2.2e-08,
                1.1e-07,
            )
        ),
        "azure/eu/gpt-5.6-sol": frozenset(
            (
                4.4e-07,
                5.5e-07,
            )
        ),
        "azure/eu/gpt-5.6-terra": frozenset(
            (
                2.2e-07,
                2.75e-07,
            )
        ),
        "azure/eu/gpt-6-astra": frozenset(
            (
                1.1e-06,
                1.2e-06,
            )
        ),
        "azure/eu/gpt-6-luna": frozenset((1.2e-08,)),
        "azure/eu/gpt-6-sol": frozenset((2.4e-07,)),
        "azure/eu/gpt-6.1-sol": frozenset((1.2e-07,)),
        "azure/eu/gpt-6.1-terra": frozenset((6e-08,)),
        "azure/eu/gpt-6.2-astra": frozenset((4.8e-07,)),
        "azure/eu/gpt-6.2-sol": frozenset((1.2e-07,)),
        "azure/eu/gpt-6.3-astra": frozenset(
            (
                4.4e-07,
                4.8e-07,
            )
        ),
        "azure/gpt-5.4": frozenset((2.5e-07,)),
        "azure/gpt-5.4-2026-03-05": frozenset((2.5e-07,)),
        "azure/gpt-5.4-pro": frozenset((3e-06,)),
        "azure/gpt-5.4-pro-2026-03-05": frozenset((3e-06,)),
        "azure/gpt-5.5": frozenset((5e-07,)),
        "azure/gpt-5.5-2026-04-23": frozenset((5e-07,)),
        "azure/gpt-5.5-2026-04-24": frozenset((5e-07,)),
        "azure/gpt-5.5-pro": frozenset((3e-06,)),
        "azure/gpt-5.5-pro-2026-04-23": frozenset((3e-06,)),
        "azure/gpt-5.6": frozenset(
            (
                4e-07,
                5e-07,
            )
        ),
        "azure/gpt-5.6-luna": frozenset(
            (
                2e-08,
                1e-07,
            )
        ),
        "azure/gpt-5.6-luna-2026-07-09": frozenset((2e-08,)),
        "azure/gpt-5.6-sol": frozenset(
            (
                4e-07,
                5e-07,
            )
        ),
        "azure/gpt-5.6-sol-2026-07-09": frozenset((4e-07,)),
        "azure/gpt-5.6-terra": frozenset(
            (
                2e-07,
                2.5e-07,
            )
        ),
        "azure/gpt-5.6-terra-2026-07-09": frozenset((2e-07,)),
        "azure/gpt-6-astra": frozenset((1e-06,)),
        "azure/gpt-6-astra-2026-09-03": frozenset((1e-06,)),
        "azure/gpt-6-luna": frozenset((1e-08,)),
        "azure/gpt-6-luna-2026-09-22": frozenset((1e-08,)),
        "azure/gpt-6-sol": frozenset((2e-07,)),
        "azure/gpt-6-sol-2026-09-22": frozenset((2e-07,)),
        "azure/gpt-6.1-sol": frozenset((1e-07,)),
        "azure/gpt-6.1-sol-2026-09-29": frozenset((1e-07,)),
        "azure/gpt-6.1-terra": frozenset((5e-08,)),
        "azure/gpt-6.2-astra": frozenset((4e-07,)),
        "azure/gpt-6.2-sol": frozenset((1e-07,)),
        "azure/gpt-6.3-astra": frozenset((4e-07,)),
        "azure/gpt-astra-latest": frozenset(
            (
                4e-07,
                1e-06,
            )
        ),
        "azure/gpt-luna-latest": frozenset((1e-08,)),
        "azure/gpt-sol-latest": frozenset((1e-07,)),
        "azure/gpt-terra-latest": frozenset((5e-08,)),
        "azure/us-gov/gpt-5.6-luna": frozenset((2.75e-08,)),
        "azure/us-gov/gpt-5.6-sol": frozenset((5.5e-07,)),
        "azure/us-gov/gpt-5.6-terra": frozenset((2.75e-07,)),
        "azure/us/gpt-5.4": frozenset(
            (
                2.75e-07,
                2.8e-07,
            )
        ),
        "azure/us/gpt-5.4-2026-03-05": frozenset(
            (
                2.75e-07,
                2.8e-07,
            )
        ),
        "azure/us/gpt-5.5": frozenset((5.5e-07,)),
        "azure/us/gpt-5.5-2026-04-23": frozenset((5.5e-07,)),
        "azure/us/gpt-5.5-2026-04-24": frozenset((5.5e-07,)),
        "azure/us/gpt-5.6": frozenset(
            (
                4.4e-07,
                5.5e-07,
            )
        ),
        "azure/us/gpt-5.6-luna": frozenset(
            (
                2.2e-08,
                1.1e-07,
            )
        ),
        "azure/us/gpt-5.6-sol": frozenset(
            (
                4.4e-07,
                5.5e-07,
            )
        ),
        "azure/us/gpt-5.6-terra": frozenset(
            (
                2.2e-07,
                2.75e-07,
            )
        ),
        "azure/us/gpt-6-astra": frozenset((1.1e-06,)),
        "azure/us/gpt-6-luna": frozenset((1.1e-08,)),
        "azure/us/gpt-6-sol": frozenset((2.2e-07,)),
        "azure/us/gpt-6.1-sol": frozenset((1.1e-07,)),
        "azure/us/gpt-6.1-terra": frozenset((5.5e-08,)),
        "azure/us/gpt-6.2-astra": frozenset((4.4e-07,)),
        "azure/us/gpt-6.2-sol": frozenset((1.1e-07,)),
        "azure/us/gpt-6.3-astra": frozenset((4.4e-07,)),
        "azure_ai/claude-haiku-5-5": frozenset((1e-08,)),
        "azure_ai/claude-haiku-latest": frozenset((1e-08,)),
        "azure_ai/gpt-5.4": frozenset((2.5e-07,)),
        "azure_ai/gpt-5.4-2026-03-05": frozenset((2.5e-07,)),
        "azure_ai/gpt-5.4-pro": frozenset((3e-06,)),
        "azure_ai/gpt-5.4-pro-2026-03-05": frozenset((3e-06,)),
        "azure_ai/gpt-5.5": frozenset((5e-07,)),
        "azure_ai/gpt-5.5-2026-04-23": frozenset((5e-07,)),
        "azure_ai/gpt-5.5-2026-04-24": frozenset((5e-07,)),
        "azure_ai/gpt-5.6-luna": frozenset((2e-08,)),
        "azure_ai/gpt-5.6-luna-2026-07-09": frozenset((2e-08,)),
        "azure_ai/gpt-5.6-sol": frozenset((4e-07,)),
        "azure_ai/gpt-5.6-sol-2026-07-09": frozenset((4e-07,)),
        "azure_ai/gpt-5.6-terra": frozenset((2e-07,)),
        "azure_ai/gpt-5.6-terra-2026-07-09": frozenset((2e-07,)),
        "azure_ai/gpt-6-astra": frozenset((1e-06,)),
        "azure_ai/gpt-6-luna": frozenset((1e-08,)),
        "azure_ai/gpt-6-sol": frozenset((2e-07,)),
        "azure_ai/gpt-6.1-sol": frozenset((1e-07,)),
        "azure_ai/gpt-6.1-terra": frozenset((5e-08,)),
        "azure_ai/gpt-6.2-astra": frozenset((4e-07,)),
        "azure_ai/gpt-6.2-sol": frozenset((1e-07,)),
        "azure_ai/gpt-astra-latest": frozenset(
            (
                4e-07,
                1e-06,
            )
        ),
        "azure_ai/gpt-luna-latest": frozenset((1e-08,)),
        "azure_ai/gpt-sol-latest": frozenset((1e-07,)),
        "azure_ai/gpt-terra-latest": frozenset((5e-08,)),
        "azure_ai/grok-4.3": frozenset((2e-07,)),
        "azure_ai/grok-4.6": frozenset((5e-07,)),
        "azure_ai/grok-4.7": frozenset((5e-07,)),
        "azure_ai/grok-latest": frozenset((5e-07,)),
        "bedrock/claude-haiku-latest": frozenset((1e-08,)),
        "bedrock/claude_platform/claude-haiku-5-5": frozenset((1e-08,)),
        "bedrock/gpt-astra-latest": frozenset(
            (
                4e-07,
                1e-06,
            )
        ),
        "bedrock/gpt-luna-latest": frozenset((1e-08,)),
        "bedrock/gpt-sol-latest": frozenset((1e-07,)),
        "bedrock/gpt-terra-latest": frozenset((5e-08,)),
        "bedrock/us-gov-east-1/anthropic.claude-haiku-5-5": frozenset((1.2e-08,)),
        "bedrock/us-gov-west-1/anthropic.claude-haiku-5-5": frozenset((1.2e-08,)),
        "bedrock_mantle/anthropic.claude-haiku-5-5": frozenset((1.1e-08,)),
        "bedrock_mantle/claude-haiku-latest": frozenset((1.1e-08,)),
        "bedrock_mantle/gpt-astra-latest": frozenset(
            (
                4.4e-07,
                1.1e-06,
            )
        ),
        "bedrock_mantle/gpt-luna-latest": frozenset((1.1e-08,)),
        "bedrock_mantle/gpt-sol-latest": frozenset((1.1e-07,)),
        "bedrock_mantle/gpt-terra-latest": frozenset((5.5e-08,)),
        "bedrock_mantle/openai.gpt-5.4": frozenset((2.75e-07,)),
        "bedrock_mantle/openai.gpt-5.5": frozenset((5.5e-07,)),
        "bedrock_mantle/openai.gpt-5.6-luna": frozenset(
            (
                2.2e-08,
                1.1e-07,
            )
        ),
        "bedrock_mantle/openai.gpt-5.6-sol": frozenset(
            (
                4.4e-07,
                5.5e-07,
            )
        ),
        "bedrock_mantle/openai.gpt-5.6-terra": frozenset(
            (
                2.2e-07,
                2.75e-07,
            )
        ),
        "bedrock_mantle/openai.gpt-6-astra": frozenset((1.1e-06,)),
        "bedrock_mantle/openai.gpt-6-cyber": frozenset((2.2e-06,)),
        "bedrock_mantle/openai.gpt-6-luna": frozenset((1.1e-08,)),
        "bedrock_mantle/openai.gpt-6-sol": frozenset((2.2e-07,)),
        "bedrock_mantle/openai.gpt-6.1-sol": frozenset((1.1e-07,)),
        "bedrock_mantle/openai.gpt-6.1-terra": frozenset((5.5e-08,)),
        "bedrock_mantle/openai.gpt-6.2-astra": frozenset((4.4e-07,)),
        "bedrock_mantle/openai.gpt-6.2-cyber": frozenset((2.2e-06,)),
        "bedrock_mantle/openai.gpt-6.2-sol": frozenset((1.1e-07,)),
        "bedrock_mantle/openai.gpt-6.3-astra": frozenset((4.4e-07,)),
        "bedrock_mantle/openai.gpt-daybreak-blue-5.6-sol": frozenset(
            (
                4.4e-07,
                5.5e-07,
            )
        ),
        "bedrock_mantle/openai.gpt-daybreak-blue-6-luna": frozenset((1.1e-08,)),
        "bedrock_mantle/openai.gpt-daybreak-blue-6-sol": frozenset((2.2e-07,)),
        "bedrock_mantle/us-gov-east-1/openai.gpt-5.6-luna": frozenset(
            (
                2.64e-08,
                2.7e-08,
            )
        ),
        "bedrock_mantle/us-gov-east-1/openai.gpt-5.6-terra": frozenset(
            (
                2.64e-07,
                2.7e-07,
            )
        ),
        "bedrock_mantle/us-gov-west-1/anthropic.claude-haiku-5-5": frozenset((1.2e-08,)),
        "bedrock_mantle/us-gov-west-1/openai.gpt-5.6-luna": frozenset(
            (
                2.64e-08,
                2.7e-08,
            )
        ),
        "bedrock_mantle/us-gov-west-1/openai.gpt-5.6-terra": frozenset(
            (
                2.64e-07,
                2.7e-07,
            )
        ),
        "ca.anthropic.claude-haiku-5-5": frozenset((1.1e-08,)),
        "claude-haiku-5-5": frozenset((1e-08,)),
        "claude-haiku-latest": frozenset((1e-08,)),
        "claude-sonnet-4-5-20250929-v1:0": frozenset((3e-07,)),
        "databricks/claude-haiku-latest": frozenset((1.001e-08,)),
        "databricks/databricks-claude-haiku-5-5": frozenset((1.001e-08,)),
        "databricks/databricks-gemini-3-1-pro": frozenset((2.4997e-07,)),
        "databricks/databricks-gpt-5-4": frozenset((2.4997e-07,)),
        "databricks/databricks-gpt-5-5": frozenset((5.0001e-07,)),
        "databricks/databricks-gpt-5-6-luna": frozenset(
            (
                2.002e-08,
                1.0003e-07,
            )
        ),
        "databricks/databricks-gpt-5-6-sol": frozenset(
            (
                3.9998e-07,
                5.0001e-07,
            )
        ),
        "databricks/databricks-gpt-5-6-terra": frozenset(
            (
                1.9999e-07,
                2.4997e-07,
            )
        ),
        "databricks/databricks-gpt-6-1-sol": frozenset((1.0003e-07,)),
        "databricks/databricks-gpt-6-1-terra": frozenset((4.998e-08,)),
        "databricks/databricks-gpt-6-astra": frozenset((1.00002e-06,)),
        "databricks/databricks-gpt-6-luna": frozenset((1.001e-08,)),
        "databricks/databricks-gpt-6-sol": frozenset((1.9999e-07,)),
        "databricks/databricks-grok-4-7": frozenset(
            (
                5.0002e-07,
                6.2503e-07,
            )
        ),
        "databricks/gpt-astra-latest": frozenset((1.00002e-06,)),
        "databricks/gpt-luna-latest": frozenset((1.001e-08,)),
        "databricks/gpt-sol-latest": frozenset((1.0003e-07,)),
        "databricks/gpt-terra-latest": frozenset((4.998e-08,)),
        "databricks/grok-latest": frozenset(
            (
                5.0002e-07,
                6.2503e-07,
            )
        ),
        "databricks/system.ai.gpt-6-2-astra": frozenset(
            (
                3.9998e-07,
                4e-07,
            )
        ),
        "databricks/system.ai.gpt-6-2-sol": frozenset(
            (
                1e-07,
                1.0003e-07,
            )
        ),
        "databricks/system.ai.gpt-6-3-astra": frozenset(
            (
                3.9998e-07,
                4e-07,
            )
        ),
        "daybreak-blue-latest": frozenset(
            (
                4e-07,
                5e-07,
            )
        ),
        "daybreak-red-latest": frozenset((1.25e-06,)),
        "empiriolabs/fugu-ultra-v1-0": frozenset(
            (
                5e-07,
                1.5e-06,
            )
        ),
        "empiriolabs/fugu-ultra-v1-1": frozenset((5e-07,)),
        "empiriolabs/fugu-ultra-v2-0": frozenset((5e-07,)),
        "empiriolabs/glm-5-1": frozenset(
            (
                1.65e-07,
                2e-07,
            )
        ),
        "empiriolabs/minimax-m3": frozenset((4.5e-08,)),
        "empiriolabs/minimax-m3:priority": frozenset((6.75e-08,)),
        "empiriolabs/qwen3-7-flash": frozenset((6e-09,)),
        "empiriolabs/qwen3-7-flash:variant1": frozenset((6e-09,)),
        "empiriolabs/qwen3-7-plus": frozenset((9e-08,)),
        "empiriolabs/qwen3-7-plus:variant1": frozenset(
            (
                5.6e-08,
                6.5e-08,
            )
        ),
        "empiriolabs/seed-2-0-code": frozenset((1.1e-07,)),
        "empiriolabs/seed-2-0-lite": frozenset((5.4e-08,)),
        "empiriolabs/seed-2-0-mini": frozenset((2.2e-08,)),
        "empiriolabs/seed-2-0-pro": frozenset((1.1e-07,)),
        "eu.anthropic.claude-haiku-5-5": frozenset((1.1e-08,)),
        "eu.anthropic.claude-sonnet-4-20250514-v1:0": frozenset((3e-07,)),
        "eu.anthropic.claude-sonnet-4-5-20250929-v1:0": frozenset((3.3e-07,)),
        "gemini-2.5-pro": frozenset((1.25e-07,)),
        "gemini-3.1-pro-preview": frozenset((2e-07,)),
        "gemini-3.1-pro-preview-customtools": frozenset((2e-07,)),
        "gemini-pro-latest": frozenset(
            (
                1.25e-07,
                2e-07,
            )
        ),
        "gemini/gemini-2.5-pro": frozenset(
            (
                7.5e-08,
                1.25e-07,
            )
        ),
        "gemini/gemini-3.1-pro-preview": frozenset((2e-07,)),
        "gemini/gemini-3.1-pro-preview-customtools": frozenset((2e-07,)),
        "gemini/gemini-pro-latest": frozenset(
            (
                1.25e-07,
                2e-07,
            )
        ),
        "github_copilot/claude-haiku-5.5": frozenset((1e-08,)),
        "github_copilot/claude-haiku-latest": frozenset((1e-08,)),
        "github_copilot/gpt-5.4": frozenset((2.5e-07,)),
        "github_copilot/gpt-5.5": frozenset((5e-07,)),
        "github_copilot/gpt-5.6-luna": frozenset((2e-08,)),
        "github_copilot/gpt-5.6-sol": frozenset((4e-07,)),
        "github_copilot/gpt-5.6-terra": frozenset((2e-07,)),
        "github_copilot/gpt-6-astra": frozenset((1e-06,)),
        "github_copilot/gpt-6-luna": frozenset((1e-08,)),
        "github_copilot/gpt-6-sol": frozenset((2e-07,)),
        "github_copilot/gpt-6.1-sol": frozenset((1e-07,)),
        "github_copilot/gpt-6.1-terra": frozenset((5e-08,)),
        "github_copilot/gpt-6.2-astra": frozenset((4e-07,)),
        "github_copilot/gpt-6.2-sol": frozenset((1e-07,)),
        "github_copilot/gpt-6.3-astra": frozenset((4e-07,)),
        "github_copilot/gpt-astra-latest": frozenset(
            (
                4e-07,
                1e-06,
            )
        ),
        "github_copilot/gpt-luna-latest": frozenset((1e-08,)),
        "github_copilot/gpt-sol-latest": frozenset((1e-07,)),
        "github_copilot/gpt-terra-latest": frozenset((5e-08,)),
        "github_copilot/grok-4.5": frozenset((5e-07,)),
        "github_copilot/grok-4.6": frozenset((5e-07,)),
        "github_copilot/grok-4.7": frozenset((5e-07,)),
        "github_copilot/grok-latest": frozenset((5e-07,)),
        "global.anthropic.claude-haiku-5-5": frozenset((1e-08,)),
        "global.anthropic.claude-sonnet-4-20250514-v1:0": frozenset((3e-07,)),
        "global.anthropic.claude-sonnet-4-5-20250929-v1:0": frozenset((3e-07,)),
        "global.openai.gpt-5.4": frozenset(
            (
                2.5e-07,
                2.75e-07,
            )
        ),
        "global.openai.gpt-5.5": frozenset(
            (
                5e-07,
                5.5e-07,
            )
        ),
        "global.openai.gpt-5.6-luna": frozenset((2e-08,)),
        "global.openai.gpt-5.6-sol": frozenset(
            (
                4e-07,
                5e-07,
            )
        ),
        "global.openai.gpt-5.6-terra": frozenset((2e-07,)),
        "global.openai.gpt-6-astra": frozenset((1e-06,)),
        "global.openai.gpt-6-cyber": frozenset((2e-06,)),
        "global.openai.gpt-6-luna": frozenset((1e-08,)),
        "global.openai.gpt-6-sol": frozenset((2e-07,)),
        "global.openai.gpt-6.1-sol": frozenset((1e-07,)),
        "global.openai.gpt-6.1-terra": frozenset((5e-08,)),
        "global.openai.gpt-6.2-astra": frozenset((4e-07,)),
        "global.openai.gpt-6.2-cyber": frozenset((2e-06,)),
        "global.openai.gpt-6.2-sol": frozenset((1e-07,)),
        "global.openai.gpt-6.3-astra": frozenset((4e-07,)),
        "global.openai.gpt-daybreak-blue-5.6-sol": frozenset((4e-07,)),
        "global.openai.gpt-daybreak-blue-6-luna": frozenset((1e-08,)),
        "global.openai.gpt-daybreak-blue-6-sol": frozenset((2e-07,)),
        "gmi/xai/grok4.7": frozenset((5e-07,)),
        "gpt-5.4": frozenset((2.5e-07,)),
        "gpt-5.4-2026-03-05": frozenset((2.5e-07,)),
        "gpt-5.5": frozenset((5e-07,)),
        "gpt-5.5-2026-04-23": frozenset((5e-07,)),
        "gpt-5.6": frozenset(
            (
                4e-07,
                5e-07,
            )
        ),
        "gpt-5.6-cyber": frozenset((1.25e-06,)),
        "gpt-5.6-luna": frozenset(
            (
                2e-08,
                1e-07,
            )
        ),
        "gpt-5.6-sol": frozenset(
            (
                4e-07,
                5e-07,
            )
        ),
        "gpt-5.6-terra": frozenset(
            (
                2e-07,
                2.5e-07,
            )
        ),
        "gpt-6-astra": frozenset((1e-06,)),
        "gpt-6-astra-healthcare": frozenset((1e-06,)),
        "gpt-6-astra-law": frozenset((1e-06,)),
        "gpt-6-cyber": frozenset((2e-06,)),
        "gpt-6-luna": frozenset((1e-08,)),
        "gpt-6-luna-healthcare": frozenset((1e-08,)),
        "gpt-6-rosalind": frozenset(
            (
                1e-06,
                1.5e-06,
            )
        ),
        "gpt-6-sol": frozenset((2e-07,)),
        "gpt-6.1-sol": frozenset((1e-07,)),
        "gpt-6.1-sol-healthcare": frozenset((1e-07,)),
        "gpt-6.1-terra": frozenset((5e-08,)),
        "gpt-6.1-terra-healthcare": frozenset((5e-08,)),
        "gpt-6.2-astra": frozenset((4e-07,)),
        "gpt-6.2-astra-healthcare": frozenset((4e-07,)),
        "gpt-6.2-astra-law": frozenset((4e-07,)),
        "gpt-6.2-cyber": frozenset((2e-06,)),
        "gpt-6.2-sol": frozenset((1e-07,)),
        "gpt-6.2-sol-healthcare": frozenset((1e-07,)),
        "gpt-6.3-astra": frozenset((4e-07,)),
        "gpt-6.3-astra-healthcare": frozenset((4e-07,)),
        "gpt-6.3-astra-law": frozenset((4e-07,)),
        "gpt-astra-latest": frozenset(
            (
                4e-07,
                1e-06,
            )
        ),
        "gpt-daybreak-blue-latest": frozenset(
            (
                4e-07,
                5e-07,
            )
        ),
        "gpt-daybreak-red-latest": frozenset((1.25e-06,)),
        "gpt-luna-latest": frozenset((1e-08,)),
        "gpt-sol-latest": frozenset((1e-07,)),
        "gpt-terra-latest": frozenset((5e-08,)),
        "in.anthropic.claude-haiku-5-5": frozenset((1.1e-08,)),
        "in.openai.gpt-5.6-luna": frozenset((2.2e-08,)),
        "in.openai.gpt-5.6-terra": frozenset((2.2e-07,)),
        "jp.anthropic.claude-haiku-5-5": frozenset((1.1e-08,)),
        "jp.anthropic.claude-sonnet-4-5-20250929-v1:0": frozenset((3.3e-07,)),
        "meta/muse-ember-1.0": frozenset((4e-09,)),
        "minimax/MiniMax-M3": frozenset(
            (
                6e-08,
                1.2e-07,
            )
        ),
        "minimax/minimax-latest": frozenset((6e-08,)),
        "oci/xai.grok-4.20-0309-non-reasoning": frozenset((2e-07,)),
        "oci/xai.grok-4.20-0309-reasoning": frozenset((2e-07,)),
        "oci/xai.grok-4.20-non-reasoning": frozenset((2e-07,)),
        "oci/xai.grok-4.20-reasoning": frozenset((2e-07,)),
        "openai.gpt-6-luna": frozenset((1e-08,)),
        "openai.gpt-6-sol": frozenset((2e-07,)),
        "openai.gpt-6.2-astra": frozenset((4e-07,)),
        "openai.gpt-6.2-sol": frozenset((1e-07,)),
        "opencode_go/claude-haiku-5-5": frozenset((1e-08,)),
        "opencode_go/gpt-5.6-luna": frozenset((2e-08,)),
        "opencode_go/gpt-6-luna": frozenset((1e-08,)),
        "opencode_go/grok-4.7": frozenset((5e-07,)),
        "opencode_go/minimax-m3": frozenset((6e-08,)),
        "opencode_go/qwen3.7-plus": frozenset((4e-08,)),
        "openrouter/openai/gpt-6.2-astra": frozenset((4e-07,)),
        "openrouter/openai/gpt-6.2-sol": frozenset((1e-07,)),
        "perplexity/anthropic/claude-haiku-5-5": frozenset((1e-08,)),
        "perplexity/google/gemini-3.1-pro-preview": frozenset((2e-07,)),
        "perplexity/openai/gpt-5.5": frozenset((5e-07,)),
        "perplexity/openai/gpt-5.6-luna": frozenset((2e-08,)),
        "perplexity/openai/gpt-5.6-sol": frozenset(
            (
                4e-07,
                5e-07,
            )
        ),
        "perplexity/openai/gpt-5.6-terra": frozenset((2e-07,)),
        "perplexity/openai/gpt-6-astra": frozenset((1e-06,)),
        "perplexity/openai/gpt-6-luna": frozenset((1e-08,)),
        "perplexity/openai/gpt-6-sol": frozenset((2e-07,)),
        "perplexity/openai/gpt-6.1-sol": frozenset((1e-07,)),
        "perplexity/openai/gpt-6.1-terra": frozenset((5e-08,)),
        "perplexity/openai/gpt-6.2-astra": frozenset((4e-07,)),
        "perplexity/openai/gpt-6.2-sol": frozenset((1e-07,)),
        "perplexity/xai/grok-4.5": frozenset((3e-07,)),
        "perplexity/xai/grok-4.6": frozenset((5e-07,)),
        "perplexity/xai/grok-4.7": frozenset((5e-07,)),
        "perplexity_orchestrator/anthropic/claude-haiku-5-5": frozenset((1e-08,)),
        "perplexity_orchestrator/openai/gpt-5.4": frozenset((2.5e-07,)),
        "perplexity_orchestrator/openai/gpt-5.5": frozenset((5e-07,)),
        "perplexity_orchestrator/openai/gpt-5.6-luna": frozenset((2e-08,)),
        "perplexity_orchestrator/openai/gpt-5.6-sol": frozenset(
            (
                4e-07,
                5e-07,
            )
        ),
        "perplexity_orchestrator/openai/gpt-5.6-terra": frozenset((2e-07,)),
        "perplexity_orchestrator/openai/gpt-6-astra": frozenset((1e-06,)),
        "perplexity_orchestrator/openai/gpt-6-luna": frozenset((1e-08,)),
        "perplexity_orchestrator/openai/gpt-6-sol": frozenset((2e-07,)),
        "perplexity_orchestrator/openai/gpt-6.1-sol": frozenset((1e-07,)),
        "perplexity_orchestrator/openai/gpt-6.1-terra": frozenset((5e-08,)),
        "perplexity_orchestrator/openai/gpt-6.2-astra": frozenset((4e-07,)),
        "perplexity_orchestrator/openai/gpt-6.2-sol": frozenset((1e-07,)),
        "perplexity_orchestrator/xai/grok-4.5": frozenset((3e-07,)),
        "perplexity_orchestrator/xai/grok-4.6": frozenset((5e-07,)),
        "perplexity_orchestrator/xai/grok-4.7": frozenset((5e-07,)),
        "qwen_ai_platform/glm-5.1": frozenset((2.6e-07,)),
        "streamlake/minimax-m3": frozenset((1.2e-07,)),
        "tencent/minimax-m3": frozenset((6e-08,)),
        "us-gov.anthropic.claude-haiku-5-5": frozenset((1.2e-08,)),
        "us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0": frozenset(
            (
                3.3e-07,
                3.6e-07,
            )
        ),
        "us-gov.openai.gpt-5.6-luna": frozenset(
            (
                2.64e-08,
                2.7e-08,
            )
        ),
        "us-gov.openai.gpt-5.6-terra": frozenset(
            (
                2.64e-07,
                2.7e-07,
            )
        ),
        "us.anthropic.claude-haiku-5-5": frozenset((1.1e-08,)),
        "us.anthropic.claude-sonnet-4-20250514-v1:0": frozenset((3e-07,)),
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0": frozenset((3.3e-07,)),
        "us.openai.gpt-5.4": frozenset((2.75e-07,)),
        "us.openai.gpt-5.5": frozenset((5.5e-07,)),
        "us.openai.gpt-5.6-luna": frozenset((2.2e-08,)),
        "us.openai.gpt-5.6-sol": frozenset(
            (
                4.4e-07,
                5.5e-07,
            )
        ),
        "us.openai.gpt-5.6-terra": frozenset((2.2e-07,)),
        "us.openai.gpt-6-astra": frozenset((1.1e-06,)),
        "us.openai.gpt-6-cyber": frozenset((2.2e-06,)),
        "us.openai.gpt-6-luna": frozenset((1.1e-08,)),
        "us.openai.gpt-6-sol": frozenset((2.2e-07,)),
        "us.openai.gpt-6.1-sol": frozenset((1.1e-07,)),
        "us.openai.gpt-6.1-terra": frozenset((5.5e-08,)),
        "us.openai.gpt-6.2-astra": frozenset((4.4e-07,)),
        "us.openai.gpt-6.2-cyber": frozenset((2.2e-06,)),
        "us.openai.gpt-6.2-sol": frozenset((1.1e-07,)),
        "us.openai.gpt-6.3-astra": frozenset((4.4e-07,)),
        "us.openai.gpt-daybreak-blue-5.6-sol": frozenset((4.4e-07,)),
        "us.openai.gpt-daybreak-blue-6-luna": frozenset((1.1e-08,)),
        "us.openai.gpt-daybreak-blue-6-sol": frozenset((2.2e-07,)),
        "vercel_ai_gateway/google/gemini-2.5-pro": frozenset((1.25e-07,)),
        "vercel_ai_gateway/openai/gpt-6-luna-decisions": frozenset((1e-08,)),
        "vertex_ai/claude-haiku-5-5": frozenset((1e-08,)),
        "vertex_ai/claude-haiku-5-5@default": frozenset((1e-08,)),
        "vertex_ai/claude-haiku-latest": frozenset((1e-08,)),
        "vertex_ai/claude-sonnet-4-5": frozenset((3e-07,)),
        "vertex_ai/claude-sonnet-4-5@20250929": frozenset((3e-07,)),
        "vertex_ai/gemini-3-pro-preview": frozenset((2e-07,)),
        "vertex_ai/gemini-3.1-pro-preview": frozenset((2e-07,)),
        "vertex_ai/gemini-3.1-pro-preview-customtools": frozenset((2e-07,)),
        "vertex_ai/grok-latest": frozenset((5e-07,)),
        "vertex_ai/meta/muse-ember-1.0": frozenset((4e-09,)),
        "vertex_ai/xai/grok-4.20-non-reasoning": frozenset((2e-07,)),
        "vertex_ai/xai/grok-4.20-reasoning": frozenset((2e-07,)),
        "vertex_ai/xai/grok-4.3": frozenset((2e-07,)),
        "vertex_ai/xai/grok-4.6": frozenset((5e-07,)),
        "vertex_ai/xai/grok-4.7": frozenset((5e-07,)),
        "xai/grok-4.20": frozenset((2e-07,)),
        "xai/grok-4.20-0309": frozenset((2e-07,)),
        "xai/grok-4.20-0309-non-reasoning": frozenset((2e-07,)),
        "xai/grok-4.20-0309-reasoning": frozenset((2e-07,)),
        "xai/grok-4.20-beta": frozenset((2e-07,)),
        "xai/grok-4.20-beta-0309": frozenset((2e-07,)),
        "xai/grok-4.20-beta-0309-non-reasoning": frozenset((2e-07,)),
        "xai/grok-4.20-beta-0309-reasoning": frozenset((2e-07,)),
        "xai/grok-4.20-beta-latest": frozenset((2e-07,)),
        "xai/grok-4.20-beta-latest-non-reasoning": frozenset((2e-07,)),
        "xai/grok-4.20-beta-latest-reasoning": frozenset((2e-07,)),
        "xai/grok-4.20-beta-non-reasoning": frozenset((2e-07,)),
        "xai/grok-4.20-beta-reasoning": frozenset((2e-07,)),
        "xai/grok-4.20-experimental-beta-0304": frozenset((2e-07,)),
        "xai/grok-4.20-experimental-beta-0304-non-reasoning": frozenset((2e-07,)),
        "xai/grok-4.20-experimental-beta-0304-reasoning": frozenset((2e-07,)),
        "xai/grok-4.20-experimental-beta-latest": frozenset((2e-07,)),
        "xai/grok-4.20-experimental-beta-non-reasoning-latest": frozenset((2e-07,)),
        "xai/grok-4.20-experimental-beta-reasoning-latest": frozenset((2e-07,)),
        "xai/grok-4.20-multi-agent": frozenset((2e-07,)),
        "xai/grok-4.20-multi-agent-0309": frozenset((2e-07,)),
        "xai/grok-4.20-multi-agent-beta-0309": frozenset((2e-07,)),
        "xai/grok-4.20-multi-agent-beta-latest": frozenset((2e-07,)),
        "xai/grok-4.20-multi-agent-experimental-beta-0304": frozenset((2e-07,)),
        "xai/grok-4.20-multi-agent-experimental-beta-latest": frozenset((2e-07,)),
        "xai/grok-4.20-multi-agent-latest": frozenset((2e-07,)),
        "xai/grok-4.20-non-reasoning": frozenset((2e-07,)),
        "xai/grok-4.20-non-reasoning-gv2": frozenset((2e-07,)),
        "xai/grok-4.20-non-reasoning-latest": frozenset((2e-07,)),
        "xai/grok-4.20-reasoning": frozenset((2e-07,)),
        "xai/grok-4.20-reasoning-gv2": frozenset((2e-07,)),
        "xai/grok-4.20-reasoning-latest": frozenset((2e-07,)),
        "xai/grok-4.3": frozenset((2e-07,)),
        "xai/grok-4.3-latest": frozenset((2e-07,)),
        "xai/grok-4.5": frozenset(
            (
                3e-07,
                5e-07,
            )
        ),
        "xai/grok-4.5-latest": frozenset(
            (
                3e-07,
                5e-07,
            )
        ),
        "xai/grok-4.6": frozenset((5e-07,)),
        "xai/grok-4.6-latest": frozenset((5e-07,)),
        "xai/grok-4.7": frozenset((5e-07,)),
        "xai/grok-4.7-latest": frozenset((5e-07,)),
        "xai/grok-build-0.1": frozenset((2e-07,)),
        "xai/grok-build-latest": frozenset((3e-07,)),
        "xai/grok-code-fast": frozenset(
            (
                2e-08,
                2e-07,
            )
        ),
        "xai/grok-code-fast-1": frozenset(
            (
                2e-08,
                2e-07,
            )
        ),
        "xai/grok-code-fast-1-0825": frozenset(
            (
                2e-08,
                2e-07,
            )
        ),
        "xai/grok-latest": frozenset((5e-07,)),
    }
)
