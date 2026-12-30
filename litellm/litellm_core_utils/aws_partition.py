import re
import urllib.parse
from types import MappingProxyType
from typing import Final, NamedTuple


class AwsPartition(NamedTuple):
    partition: str
    dns_suffix: str


_COMMERCIAL_PARTITION: Final = AwsPartition(partition="aws", dns_suffix="amazonaws.com")

_PARTITIONS_BY_REGION_PREFIX: Final = MappingProxyType(
    {
        "cn-": AwsPartition(partition="aws-cn", dns_suffix="amazonaws.com.cn"),
        "us-gov-": AwsPartition(partition="aws-us-gov", dns_suffix="amazonaws.com"),
        "us-isob-": AwsPartition(partition="aws-iso-b", dns_suffix="sc2s.sgov.gov"),
        "us-isof-": AwsPartition(partition="aws-iso-f", dns_suffix="csp.hci.ic.gov"),
        "us-iso-": AwsPartition(partition="aws-iso", dns_suffix="c2s.ic.gov"),
        "eu-isoe-": AwsPartition(partition="aws-iso-e", dns_suffix="cloud.adc-e.uk"),
    }
)

_BEDROCK_ARN_PATTERN: Final = re.compile(r"arn:aws(?:-[a-z0-9-]+)?:bedrock")
_BEDROCK_ARN_PREFIX_PATTERN: Final = re.compile(r"\Aarn:aws(?:-[a-z0-9-]+)?:bedrock:")
_AWS_ARN_PATTERN: Final = re.compile(r"arn:aws(?:-[a-z0-9-]+)?:")
_BEDROCK_ARN_REGION_PATTERN: Final = re.compile(r"\Aarn:aws(?:-[a-z0-9-]+)?:bedrock:(?P<region>[a-z0-9-]+):")
_BEDROCK_HOST_PATTERN: Final = re.compile(
    r"(?:vpce-[a-z0-9-]+\.)?bedrock[a-z0-9-]*\.(?P<region>[a-z]{2}(?:-[a-z]+)+-\d+)\.(?:vpce\.)?(?P<dns_suffix>.+)"
)


def get_aws_partition(aws_region_name: str | None) -> AwsPartition:
    if not aws_region_name:
        return _COMMERCIAL_PARTITION
    return next(
        (partition for prefix, partition in _PARTITIONS_BY_REGION_PREFIX.items() if aws_region_name.startswith(prefix)),
        _COMMERCIAL_PARTITION,
    )


def get_aws_dns_suffix(aws_region_name: str | None) -> str:
    return get_aws_partition(aws_region_name).dns_suffix


def get_bedrock_host_region(url: str | None) -> str | None:
    if not url:
        return None
    match: Final = _BEDROCK_HOST_PATTERN.fullmatch(urllib.parse.urlparse(url).hostname or "")
    if match is None or get_aws_dns_suffix(match["region"]) != match["dns_suffix"]:
        return None
    return match["region"]


_AWS_DNS_SUFFIXES: Final = frozenset(
    {partition.dns_suffix for partition in (_COMMERCIAL_PARTITION, *_PARTITIONS_BY_REGION_PREFIX.values())}
    | {"api.aws"}
)


def is_aws_service_host(url: str, service: str) -> bool:
    host: Final = urllib.parse.urlparse(url).hostname or ""
    names_the_service: Final = not {service, f"{service}-fips"}.isdisjoint(host.split("."))
    return names_the_service and any(host.endswith(f".{suffix}") for suffix in _AWS_DNS_SUFFIXES)


def get_bedrock_arn_region(value: str) -> str | None:
    match: Final = _BEDROCK_ARN_REGION_PATTERN.match(urllib.parse.unquote(value))
    return match["region"] if match is not None else None


def get_aws_arn_prefix(aws_region_name: str | None) -> str:
    return f"arn:{get_aws_partition(aws_region_name).partition}:"


def contains_bedrock_arn(value: str) -> bool:
    return _BEDROCK_ARN_PATTERN.search(value) is not None


def strip_to_bedrock_arn(value: str) -> str:
    match: Final = _BEDROCK_ARN_PATTERN.search(value)
    return value if match is None else value[match.start() :]


def is_bedrock_arn(value: str) -> bool:
    return _BEDROCK_ARN_PREFIX_PATTERN.match(value) is not None


def contains_aws_arn(value: str) -> bool:
    return _AWS_ARN_PATTERN.search(value) is not None
