"""
JSONPath Extractor Module

Extracts field values from data using simple JSONPath-like expressions.
"""

from collections.abc import Mapping, Sequence
from itertools import chain
from typing import Final

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping


def _json_object(value: object) -> Mapping[str, object] | None:
    mapping: Final = as_str_mapping(value)
    return mapping if isinstance(value, dict) else None


def _matched_values(match: object) -> Sequence[object]:
    listed: Final = as_object_list(match)
    return listed if listed is not None else (match,)


def _walk(current: object, parts: Sequence[str]) -> object:
    if not parts:
        return current

    head, rest = parts[0], parts[1:]
    if head != "[*]":
        mapping: Final = _json_object(current)
        return None if mapping is None else _walk(mapping.get(head), rest)

    items: Final = as_object_list(current)
    if items is None or not rest:
        return items

    matches: Final = (_walk(item, rest) for item in items)
    return list(chain.from_iterable(_matched_values(match) for match in matches if match)) or None


class JsonPathExtractor:
    """Extracts field values from data using JSONPath-like expressions."""

    @staticmethod
    def extract_fields(
        data: Mapping[str, object],
        jsonpath_expressions: list[str],
    ) -> str:
        """
        Extract field values from data using JSONPath-like expressions.

        Supports simple expressions like:
        - "query" -> data["query"]
        - "documents[*].text" -> all text fields from documents array
        - "messages[*].content" -> all content fields from messages array

        Returns concatenated string of all extracted values.
        """
        extracted_values: Final[list[str]] = []

        for expr in jsonpath_expressions:
            try:
                value = JsonPathExtractor.evaluate(data, expr)
                if value:
                    listed = as_object_list(value)
                    if listed is not None:
                        extracted_values.extend([str(v) for v in listed if v])
                    else:
                        extracted_values.append(str(value))
            except Exception as e:
                verbose_proxy_logger.debug("Failed to extract field %s: %s", expr, str(e))

        return "\n".join(extracted_values)

    @staticmethod
    def evaluate(data: Mapping[str, object], expr: str) -> object:
        """
        Evaluate a simple JSONPath-like expression.

        Supports:
        - Simple key: "query" -> data["query"]
        - Nested key: "foo.bar" -> data["foo"]["bar"]
        - Array wildcard: "items[*].text" -> [item["text"] for item in data["items"]]
        - Nested array wildcards: "messages[*].content[*].text" -> one flat list of every block's text
        """
        if not expr or not data:
            return None

        return _walk(data, expr.replace("[*]", ".[*]").split("."))
