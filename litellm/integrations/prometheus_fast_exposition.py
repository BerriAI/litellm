"""Text exposition for a ``CollectorRegistry`` that is byte-identical to ``prometheus_client`` but cheaper.

``prometheus_client`` sorts and escapes every label of every sample, so a histogram series pays for its labels once
per bucket. Samples of one series arrive together and differ only in ``le``, so this renders the labels once per
series and yields one chunk per metric family instead of one string for the whole registry.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Final, Literal, TypeAlias

from prometheus_client import CollectorRegistry, Metric
from prometheus_client.openmetrics.exposition import (
    _is_valid_exemplar_metric,  # pyright: ignore[reportPrivateUsage, reportUnknownVariableType]  # the exemplar rule the library's own encoder applies, shipped without annotations
)
from prometheus_client.samples import Sample
from prometheus_client.utils import (
    floatToGoString,  # pyright: ignore[reportUnknownVariableType]  # shipped without annotations
)

ExpositionFormat: TypeAlias = Literal["text", "openmetrics"]

_TEXT_TYPE_NAMES: Final = {"info": "gauge", "stateset": "gauge", "gaugehistogram": "histogram", "unknown": "untyped"}
_TEXT_NAME_SUFFIXES: Final = {"counter": "_total", "info": "_info"}
_OPENMETRICS_ONLY_SUFFIXES: Final = ("_created", "_gsum", "_gcount")
_BUCKET_LABEL: Final = "le"


def _escape_value(value: str) -> str:
    return value.replace("\\", r"\\").replace("\n", r"\n").replace('"', r"\"")


def _escape_help(text: str) -> str:
    return text.replace("\\", r"\\").replace("\n", r"\n")


def _render_labels(labels: Mapping[str, str]) -> str:
    return "{" + ",".join([f'{name}="{_escape_value(value)}"' for name, value in sorted(labels.items())]) + "}"


class _SeriesLabels:
    """Renders a sample's labels, reusing the previous sample's text when only its trailing ``le`` differs."""

    __slots__ = ("_names", "_prefix", "_rendered", "_suffix", "_values")

    def __init__(self) -> None:
        self._names: tuple[str, ...] | None = None
        self._values: tuple[str, ...] | None = None
        self._rendered = ""
        self._prefix = ""
        self._suffix = ""

    def render(self, labels: Mapping[str, str]) -> str:
        if not labels:
            return ""
        names: Final = tuple(labels)
        values: Final = tuple(labels.values())
        if names[-1] != _BUCKET_LABEL:
            if values != self._values or names != self._names:
                self._names, self._values, self._rendered = names, values, _render_labels(labels)
            return self._rendered
        series_names: Final = names[:-1]
        series_values: Final = values[:-1]
        if series_values != self._values or series_names != self._names:
            ordered: Final = sorted(zip(series_names, series_values, strict=True))
            before: Final = [f'{name}="{_escape_value(value)}"' for name, value in ordered if name < _BUCKET_LABEL]
            after: Final = [f'{name}="{_escape_value(value)}"' for name, value in ordered if name > _BUCKET_LABEL]
            if len(before) + len(after) != len(ordered):
                return _render_labels(labels)
            self._names, self._values = series_names, series_values
            self._rendered = "{" + ",".join(before + after) + "}" if ordered else ""
            self._prefix = "{" + "".join([f"{part}," for part in before]) + f'{_BUCKET_LABEL}="'
            self._suffix = '"' + "".join([f",{part}" for part in after]) + "}"
        return f"{self._prefix}{_escape_value(values[-1])}{self._suffix}"


def _text_sample_line(sample: Sample, labels: str) -> str:
    timestamp: Final = "" if sample.timestamp is None else f" {int(float(sample.timestamp) * 1000):d}"
    return f"{sample.name}{labels} {floatToGoString(sample.value)}{timestamp}\n"


def _text_family(metric: Metric) -> str:
    name: Final = metric.name + _TEXT_NAME_SUFFIXES.get(metric.type, "")
    lines: Final = [
        f"# HELP {name} {_escape_help(metric.documentation)}\n",
        f"# TYPE {name} {_TEXT_TYPE_NAMES.get(metric.type, metric.type)}\n",
    ]
    openmetrics_only: Final = {metric.name + suffix: suffix for suffix in _OPENMETRICS_ONLY_SUFFIXES}
    trailing: Final = [(suffix, list[str]()) for suffix in _OPENMETRICS_ONLY_SUFFIXES]
    trailing_lines: Final = dict(trailing)
    series: Final = _SeriesLabels()
    for sample in metric.samples:
        line = _text_sample_line(sample, series.render(sample.labels))
        suffix = openmetrics_only.get(sample.name)
        (lines if suffix is None else trailing_lines[suffix]).append(line)
    for suffix, suffix_lines in sorted(trailing):
        if not suffix_lines:
            continue
        lines.append(f"# HELP {metric.name}{suffix} {_escape_help(metric.documentation)}\n")
        lines.append(f"# TYPE {metric.name}{suffix} gauge\n")
        lines.extend(suffix_lines)
    return "".join(lines)


def _openmetrics_exemplar(metric: Metric, sample: Sample) -> str:
    exemplar: Final = sample.exemplar
    if not exemplar:
        return ""
    if not _is_valid_exemplar_metric(metric, sample):
        raise ValueError(f"Metric {metric.name} has exemplars, but is not a histogram bucket or counter")
    labels: Final = _render_labels(exemplar.labels) if exemplar.labels else "{}"
    if exemplar.timestamp is not None:
        return f" # {labels} {floatToGoString(exemplar.value)} {exemplar.timestamp}"
    return f" # {labels} {floatToGoString(exemplar.value)}"


def _openmetrics_family(metric: Metric) -> str:
    lines: Final = [
        f"# HELP {metric.name} {_escape_value(metric.documentation)}\n",
        f"# TYPE {metric.name} {metric.type}\n",
    ]
    if metric.unit:
        lines.append(f"# UNIT {metric.name} {metric.unit}\n")
    series: Final = _SeriesLabels()
    for sample in metric.samples:
        timestamp = "" if sample.timestamp is None else f" {sample.timestamp}"
        lines.append(
            f"{sample.name}{series.render(sample.labels)} {floatToGoString(sample.value)}{timestamp}"
            f"{_openmetrics_exemplar(metric, sample)}\n"
        )
    return "".join(lines)


def iter_exposition(registry: CollectorRegistry, exposition_format: ExpositionFormat) -> Iterator[bytes]:
    """Yield the registry's exposition one metric family at a time, in the bytes ``prometheus_client`` would emit."""
    render_family: Final = _openmetrics_family if exposition_format == "openmetrics" else _text_family
    for metric in registry.collect():
        try:
            yield render_family(metric).encode("utf-8")
        except Exception as exception:
            exception.args = (exception.args or ("",)) + (metric,)
            raise
    if exposition_format == "openmetrics":
        yield b"# EOF\n"
