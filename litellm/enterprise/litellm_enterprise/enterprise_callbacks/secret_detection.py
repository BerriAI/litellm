# +-------------------------------------------------------------+
#
#           Use SecretDetection /moderations for your LLM calls
#
# +-------------------------------------------------------------+
#  Thank you users! We ❤️ you! - Krrish & Ishaan

import os
import sys

sys.path.insert(
    0, os.path.abspath("../..")
)  # Adds the parent directory to the system path
import asyncio
import configparser
import contextlib
import contextvars
import hashlib
import importlib
import itertools
import json
import re
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache, partial
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, ClassVar, Final, Literal, Optional, TypeVar

from pydantic import JsonValue, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.llms.base_llm.guardrail_translation.utils import effective_skip_tool_message_for_guardrail
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails._content_utils import (
    iter_json_keys,
    iter_tool_json_fields,
    map_tool_json_text,
    walk_user_text,
)
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.proxy.guardrails.guardrail_hooks.hide_secrets import HideSecretsCleanScanCache
from litellm.types.utils import GenericGuardrailAPIInputs

from .secret_detection_shared_cache import SharedCleanScans, build_shared_clean_scans, clean_scan_key_prefix

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

GUARDRAIL_NAME = "hide_secrets"

GUARDRAIL_PROVIDER = "hide-secrets"

# Per-invocation tally of redacted secrets by detect-secrets plugin type; None
# means the guardrail did not run, so _process_response records nothing.
_masked_entity_count: ContextVar[Optional[dict[str, int]]] = ContextVar(
    "hide_secrets_masked_entity_count", default=None
)

# Set when a scan ran past scan_timeout_seconds under fail_open, so the run is logged as unscanned.
_scan_timed_out: ContextVar[bool] = ContextVar("hide_secrets_scan_timed_out", default=False)

# Requests with at most this many characters left to scan go to their own scan thread, so a small request never
# waits behind a large one on its worker, where before this guardrail ran off the event loop the busy worker stopped
# accepting and an idle worker took the small request.
_SMALL_SCAN_CHARS: Final = 65536
_small_scans: Final = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hide-secrets-scan-small")
_large_scans: Final = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hide-secrets-scan-large")


# How often a scan waiting for another config's settings checks whether its request gave up.
_SETTINGS_WAIT_POLL_SECONDS: Final = 0.05


class _DetectSecretsSettings:
    """detect-secrets keeps its plugin and filter settings in one process-wide object, so scans under the same config
    share it while any of them runs, and a scan under another config waits until none does. A config that is waiting
    holds back new scans of the active one, so it never starves."""

    def __init__(self) -> None:
        self._changed: Final = threading.Condition()
        self._active: tuple[str, contextlib.AbstractContextManager[object]] | None = None
        self._users = 0
        self._waiting: Final[dict[str, int]] = {}  # mutable-ok: waiting scans per config key, read under the condition

    def _must_wait(self, key: str) -> bool:
        if self._active is None:
            return False
        return self._active[0] != key or any(count for other, count in self._waiting.items() if other != key)

    @contextlib.contextmanager
    def using(
        self, key: str, config: Mapping[str, object], abandoned: Callable[[], bool]
    ) -> Generator[bool, None, None]:
        """Yield True while the scan holds the settings, or False without them once ``abandoned`` turned true
        during the wait, so a scan whose request gave up frees its thread instead of waiting on."""
        with self._changed:
            acquired: Final = self._wait_for_turn(key, abandoned)
            if acquired:
                self._activate(key, config)
        if not acquired:
            yield False
            return
        try:
            yield True
        finally:
            self._release()

    def _wait_for_turn(self, key: str, abandoned: Callable[[], bool]) -> bool:
        self._waiting[key] = self._waiting.get(key, 0) + 1  # rebind-ok: count of scans waiting on this config
        try:
            while self._must_wait(key) and not abandoned():
                _ = self._changed.wait(timeout=_SETTINGS_WAIT_POLL_SECONDS)
        finally:
            self._waiting[key] -= 1  # rebind-ok: count of scans waiting on this config
            self._changed.notify_all()
        return not self._must_wait(key)

    def _activate(self, key: str, config: Mapping[str, object]) -> None:
        from detect_secrets.settings import transient_settings

        if self._active is None:
            settings: Final[contextlib.AbstractContextManager[object]] = transient_settings(config)  # pyright: ignore[reportUnknownVariableType]  # detect-secrets is not installed for type checking
            _ = settings.__enter__()  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]  # detect-secrets is not installed for type checking
            try:
                _register_plugin_classes()
            except BaseException:
                _ = settings.__exit__(None, None, None)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]  # detect-secrets is not installed for type checking
                raise
            self._active = (key, settings)  # rebind-ok: the settings every running scan shares
        self._users += 1  # rebind-ok: scans running under the active settings

    def _release(self) -> None:
        with self._changed:
            self._users -= 1  # rebind-ok: scans running under the active settings
            if self._users or self._active is None:
                return
            _ = self._active[1].__exit__(None, None, None)
            self._active = None  # rebind-ok: no scan runs, so the next config may take over
            self._changed.notify_all()


_detect_secrets_settings: Final = _DetectSecretsSettings()

_T = TypeVar("_T")

_Findings = tuple[Mapping[str, str], ...]


@dataclass(frozen=True, slots=True)
class _CollectScanInputs:
    texts: list[str]  # mutable-ok: walk_user_text hands out each text it would scan only through its callbacks


@dataclass(frozen=True, slots=True)
class _UseScanResults:
    findings: Mapping[bytes, _Findings]


# A request is redacted in three steps: a walk on the event loop collects the texts it would scan, the scan
# thread scans the ones no worker has scanned clean yet, and a second walk on the loop rewrites the request from
# those results. The thread never touches the request, so a scan that runs out of time leaves it as it came.
_scan_plan: ContextVar[_CollectScanInputs | _UseScanResults | None] = ContextVar("hide_secrets_scan_plan", default=None)


@contextlib.contextmanager
def _planned(plan: _CollectScanInputs | _UseScanResults) -> Generator[None, None, None]:
    token: Final = _scan_plan.set(plan)
    try:
        yield
    finally:
        _scan_plan.reset(token)


def _digest(text: str) -> bytes:
    return hashlib.sha256(text.encode()).digest()


@dataclass(frozen=True, slots=True)
class _ScanOutcome:
    findings: Mapping[bytes, _Findings]
    complete: bool


@dataclass(frozen=True, slots=True)
class _ScanBudget:
    """A request's scan time, counted from when the scan thread starts on it, so time spent waiting behind other
    requests' scans never uses it up."""

    stop: threading.Event
    limit: float | None

    def abandoned_after(self, started: float) -> Callable[[], bool]:
        return lambda: self.stop.is_set() or (self.limit is not None and _scan_clock() - started >= self.limit)


# Read at call time, so tests drive scan_timeout_seconds with a controlled clock instead of real waits.
_scan_clock: Final[Callable[[], float]] = time.monotonic

_custom_plugins_path = "file://" + os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "secrets_plugins"
)
_default_detect_secrets_config = {
    "plugins_used": [
        {"name": "SoftlayerDetector"},
        {"name": "StripeDetector"},
        {"name": "NpmDetector"},
        {"name": "IbmCosHmacDetector"},
        {"name": "DiscordBotTokenDetector"},
        {"name": "BasicAuthDetector"},
        {"name": "AzureStorageKeyDetector"},
        {"name": "ArtifactoryDetector"},
        {"name": "AWSKeyDetector"},
        {"name": "CloudantDetector"},
        {"name": "IbmCloudIamDetector"},
        {"name": "JwtTokenDetector"},
        {"name": "MailchimpDetector"},
        {"name": "SquareOAuthDetector"},
        {"name": "PrivateKeyDetector"},
        {"name": "TwilioKeyDetector"},
        {
            "name": "AdafruitKeyDetector",
            "path": _custom_plugins_path + "/adafruit.py",
        },
        {
            "name": "AdobeSecretDetector",
            "path": _custom_plugins_path + "/adobe.py",
        },
        {
            "name": "AgeSecretKeyDetector",
            "path": _custom_plugins_path + "/age_secret_key.py",
        },
        {
            "name": "AirtableApiKeyDetector",
            "path": _custom_plugins_path + "/airtable_api_key.py",
        },
        {
            "name": "AlgoliaApiKeyDetector",
            "path": _custom_plugins_path + "/algolia_api_key.py",
        },
        {
            "name": "AlibabaSecretDetector",
            "path": _custom_plugins_path + "/alibaba.py",
        },
        {
            "name": "AsanaSecretDetector",
            "path": _custom_plugins_path + "/asana.py",
        },
        {
            "name": "AtlassianApiTokenDetector",
            "path": _custom_plugins_path + "/atlassian_api_token.py",
        },
        {
            "name": "AuthressAccessKeyDetector",
            "path": _custom_plugins_path + "/authress_access_key.py",
        },
        {
            "name": "BittrexDetector",
            "path": _custom_plugins_path + "/bittrex.py",
        },
        {
            "name": "BitbucketDetector",
            "path": _custom_plugins_path + "/bitbucket.py",
        },
        {
            "name": "BeamerApiTokenDetector",
            "path": _custom_plugins_path + "/beamer_api_token.py",
        },
        {
            "name": "ClojarsApiTokenDetector",
            "path": _custom_plugins_path + "/clojars_api_token.py",
        },
        {
            "name": "CodecovAccessTokenDetector",
            "path": _custom_plugins_path + "/codecov_access_token.py",
        },
        {
            "name": "CoinbaseAccessTokenDetector",
            "path": _custom_plugins_path + "/coinbase_access_token.py",
        },
        {
            "name": "ConfluentDetector",
            "path": _custom_plugins_path + "/confluent.py",
        },
        {
            "name": "ContentfulApiTokenDetector",
            "path": _custom_plugins_path + "/contentful_api_token.py",
        },
        {
            "name": "DatabricksApiTokenDetector",
            "path": _custom_plugins_path + "/databricks_api_token.py",
        },
        {
            "name": "DatadogAccessTokenDetector",
            "path": _custom_plugins_path + "/datadog_access_token.py",
        },
        {
            "name": "DefinedNetworkingApiTokenDetector",
            "path": _custom_plugins_path + "/defined_networking_api_token.py",
        },
        {
            "name": "DigitaloceanDetector",
            "path": _custom_plugins_path + "/digitalocean.py",
        },
        {
            "name": "DopplerApiTokenDetector",
            "path": _custom_plugins_path + "/doppler_api_token.py",
        },
        {
            "name": "DroneciAccessTokenDetector",
            "path": _custom_plugins_path + "/droneci_access_token.py",
        },
        {
            "name": "DuffelApiTokenDetector",
            "path": _custom_plugins_path + "/duffel_api_token.py",
        },
        {
            "name": "DynatraceApiTokenDetector",
            "path": _custom_plugins_path + "/dynatrace_api_token.py",
        },
        {
            "name": "DiscordDetector",
            "path": _custom_plugins_path + "/discord.py",
        },
        {
            "name": "DropboxDetector",
            "path": _custom_plugins_path + "/dropbox.py",
        },
        {
            "name": "EasyPostDetector",
            "path": _custom_plugins_path + "/easypost.py",
        },
        {
            "name": "EtsyAccessTokenDetector",
            "path": _custom_plugins_path + "/etsy_access_token.py",
        },
        {
            "name": "FacebookAccessTokenDetector",
            "path": _custom_plugins_path + "/facebook_access_token.py",
        },
        {
            "name": "FastlyApiKeyDetector",
            "path": _custom_plugins_path + "/fastly_api_token.py",
        },
        {
            "name": "FinicityDetector",
            "path": _custom_plugins_path + "/finicity.py",
        },
        {
            "name": "FinnhubAccessTokenDetector",
            "path": _custom_plugins_path + "/finnhub_access_token.py",
        },
        {
            "name": "FlickrAccessTokenDetector",
            "path": _custom_plugins_path + "/flickr_access_token.py",
        },
        {
            "name": "FlutterwaveDetector",
            "path": _custom_plugins_path + "/flutterwave.py",
        },
        {
            "name": "FrameIoApiTokenDetector",
            "path": _custom_plugins_path + "/frameio_api_token.py",
        },
        {
            "name": "FreshbooksAccessTokenDetector",
            "path": _custom_plugins_path + "/freshbooks_access_token.py",
        },
        {
            "name": "GCPApiKeyDetector",
            "path": _custom_plugins_path + "/gcp_api_key.py",
        },
        {
            "name": "GitHubTokenCustomDetector",
            "path": _custom_plugins_path + "/github_token.py",
        },
        {
            "name": "GitLabDetector",
            "path": _custom_plugins_path + "/gitlab.py",
        },
        {
            "name": "GitterAccessTokenDetector",
            "path": _custom_plugins_path + "/gitter_access_token.py",
        },
        {
            "name": "GoCardlessApiTokenDetector",
            "path": _custom_plugins_path + "/gocardless_api_token.py",
        },
        {
            "name": "GrafanaDetector",
            "path": _custom_plugins_path + "/grafana.py",
        },
        {
            "name": "HashiCorpTFApiTokenDetector",
            "path": _custom_plugins_path + "/hashicorp_tf_api_token.py",
        },
        {
            "name": "HerokuApiKeyDetector",
            "path": _custom_plugins_path + "/heroku_api_key.py",
        },
        {
            "name": "HubSpotApiTokenDetector",
            "path": _custom_plugins_path + "/hubspot_api_key.py",
        },
        {
            "name": "HuggingFaceDetector",
            "path": _custom_plugins_path + "/huggingface.py",
        },
        {
            "name": "IntercomApiTokenDetector",
            "path": _custom_plugins_path + "/intercom_api_key.py",
        },
        {
            "name": "JFrogDetector",
            "path": _custom_plugins_path + "/jfrog.py",
        },
        {
            "name": "JWTBase64Detector",
            "path": _custom_plugins_path + "/jwt.py",
        },
        {
            "name": "KrakenAccessTokenDetector",
            "path": _custom_plugins_path + "/kraken_access_token.py",
        },
        {
            "name": "KucoinDetector",
            "path": _custom_plugins_path + "/kucoin.py",
        },
        {
            "name": "LaunchdarklyAccessTokenDetector",
            "path": _custom_plugins_path + "/launchdarkly_access_token.py",
        },
        {
            "name": "LinearDetector",
            "path": _custom_plugins_path + "/linear.py",
        },
        {
            "name": "LinkedInDetector",
            "path": _custom_plugins_path + "/linkedin.py",
        },
        {
            "name": "LobDetector",
            "path": _custom_plugins_path + "/lob.py",
        },
        {
            "name": "MailgunDetector",
            "path": _custom_plugins_path + "/mailgun.py",
        },
        {
            "name": "MapBoxApiTokenDetector",
            "path": _custom_plugins_path + "/mapbox_api_token.py",
        },
        {
            "name": "MattermostAccessTokenDetector",
            "path": _custom_plugins_path + "/mattermost_access_token.py",
        },
        {
            "name": "MessageBirdDetector",
            "path": _custom_plugins_path + "/messagebird.py",
        },
        {
            "name": "MicrosoftTeamsWebhookDetector",
            "path": _custom_plugins_path + "/microsoft_teams_webhook.py",
        },
        {
            "name": "NetlifyAccessTokenDetector",
            "path": _custom_plugins_path + "/netlify_access_token.py",
        },
        {
            "name": "NewRelicDetector",
            "path": _custom_plugins_path + "/new_relic.py",
        },
        {
            "name": "NYTimesAccessTokenDetector",
            "path": _custom_plugins_path + "/nytimes_access_token.py",
        },
        {
            "name": "OktaAccessTokenDetector",
            "path": _custom_plugins_path + "/okta_access_token.py",
        },
        {
            "name": "OpenAIApiKeyDetector",
            "path": _custom_plugins_path + "/openai_api_key.py",
        },
        {
            "name": "PlanetScaleDetector",
            "path": _custom_plugins_path + "/planetscale.py",
        },
        {
            "name": "PostmanApiTokenDetector",
            "path": _custom_plugins_path + "/postman_api_token.py",
        },
        {
            "name": "PrefectApiTokenDetector",
            "path": _custom_plugins_path + "/prefect_api_token.py",
        },
        {
            "name": "PulumiApiTokenDetector",
            "path": _custom_plugins_path + "/pulumi_api_token.py",
        },
        {
            "name": "PyPiUploadTokenDetector",
            "path": _custom_plugins_path + "/pypi_upload_token.py",
        },
        {
            "name": "RapidApiAccessTokenDetector",
            "path": _custom_plugins_path + "/rapidapi_access_token.py",
        },
        {
            "name": "ReadmeApiTokenDetector",
            "path": _custom_plugins_path + "/readme_api_token.py",
        },
        {
            "name": "RubygemsApiTokenDetector",
            "path": _custom_plugins_path + "/rubygems_api_token.py",
        },
        {
            "name": "ScalingoApiTokenDetector",
            "path": _custom_plugins_path + "/scalingo_api_token.py",
        },
        {
            "name": "SendbirdDetector",
            "path": _custom_plugins_path + "/sendbird.py",
        },
        {
            "name": "SendGridApiTokenDetector",
            "path": _custom_plugins_path + "/sendgrid_api_token.py",
        },
        {
            "name": "SendinBlueApiTokenDetector",
            "path": _custom_plugins_path + "/sendinblue_api_token.py",
        },
        {
            "name": "SentryAccessTokenDetector",
            "path": _custom_plugins_path + "/sentry_access_token.py",
        },
        {
            "name": "ShippoApiTokenDetector",
            "path": _custom_plugins_path + "/shippo_api_token.py",
        },
        {
            "name": "ShopifyDetector",
            "path": _custom_plugins_path + "/shopify.py",
        },
        {
            "name": "SlackDetector",
            "path": _custom_plugins_path + "/slack.py",
        },
        {
            "name": "SnykApiTokenDetector",
            "path": _custom_plugins_path + "/snyk_api_token.py",
        },
        {
            "name": "SquarespaceAccessTokenDetector",
            "path": _custom_plugins_path + "/squarespace_access_token.py",
        },
        {
            "name": "SumoLogicDetector",
            "path": _custom_plugins_path + "/sumologic.py",
        },
        {
            "name": "TelegramBotApiTokenDetector",
            "path": _custom_plugins_path + "/telegram_bot_api_token.py",
        },
        {
            "name": "TravisCiAccessTokenDetector",
            "path": _custom_plugins_path + "/travisci_access_token.py",
        },
        {
            "name": "TwitchApiTokenDetector",
            "path": _custom_plugins_path + "/twitch_api_token.py",
        },
        {
            "name": "TwitterDetector",
            "path": _custom_plugins_path + "/twitter.py",
        },
        {
            "name": "TypeformApiTokenDetector",
            "path": _custom_plugins_path + "/typeform_api_token.py",
        },
        {
            "name": "VaultDetector",
            "path": _custom_plugins_path + "/vault.py",
        },
        {
            "name": "YandexDetector",
            "path": _custom_plugins_path + "/yandex.py",
        },
        {
            "name": "ZendeskSecretKeyDetector",
            "path": _custom_plugins_path + "/zendesk_secret_key.py",
        },
        {
            "name": "CredentialKeywordDetector",
            "path": _custom_plugins_path + "/credential_keyword.py",
        },
        {"name": "Base64HighEntropyString", "limit": 4.5},
        {"name": "HexHighEntropyString", "limit": 3.0},
    ],
}


class _RemovedPlugin(TypedDict):
    name: ReadOnly[str]


_PLUGINS: Final = TypeAdapter(list[dict[str, JsonValue]])

_PLUGIN_NAMES: Final = TypeAdapter(list[str])

_REMOVED_PLUGINS: Final = TypeAdapter(list[_RemovedPlugin])

_BUNDLED_PLUGIN_PATHS: Final = MappingProxyType(
    {plugin["name"]: plugin["path"] for plugin in _default_detect_secrets_config["plugins_used"] if "path" in plugin}
)


def _with_plugin_path(
    plugin: Mapping[str, JsonValue], own_classes: Mapping[str, frozenset[str] | None]
) -> Mapping[str, JsonValue]:
    """``plugin`` as given when its path loads the class it names or is one of the guardrail's own plugin files
    (``own_classes``) that cannot be imported, whose scan then reports that, or else with the path of the first of
    those files that defines that class, or else of the bundled detector it names, since detect-secrets loads a
    file detector only from its path."""
    name: Final = plugin.get("name")
    given: Final = plugin.get("path")
    given_classes: Final = own_classes.get(given, frozenset()) if isinstance(given, str) else frozenset[str]()
    if (
        isinstance(name, str)
        and isinstance(given, str)
        and (given == _BUNDLED_PLUGIN_PATHS.get(name) or given_classes is None or name in given_classes)
    ):
        return plugin
    own_path: Final = next(
        (path for path, names in own_classes.items() if names is not None and name in names), None
    )
    if own_path is not None:
        return {**plugin, "path": own_path}
    if not isinstance(name, str) or name not in _BUNDLED_PLUGIN_PATHS:
        return plugin
    if plugin.get("path", _BUNDLED_PLUGIN_PATHS[name]) != _BUNDLED_PLUGIN_PATHS[name]:
        verbose_proxy_logger.warning(
            "hide-secrets plugin %s: %s does not load a class of that name, so the bundled detector is used",
            name,
            plugin["path"],
        )
    return {**plugin, "path": _BUNDLED_PLUGIN_PATHS[name]}


def _plugin_entries(plugins_used: object) -> Mapping[str, Mapping[str, JsonValue]] | None:
    """``plugins_used`` by detector name, keeping the last entry of each name as detect-secrets does,
    or None when it is not a list of plugin entries, which detect-secrets then rejects on every scan."""
    try:
        plugins: Final = _PLUGINS.validate_python(plugins_used)
        names: Final = _PLUGIN_NAMES.validate_python([plugin.get("name") for plugin in plugins])
    except ValidationError:
        return None
    return dict(zip(names, plugins, strict=True))


def _plugin_class_names(path: str) -> frozenset[str] | None:
    """``__name__`` of each plugin class the file at a detect-secrets plugin ``path`` binds, by which detect-secrets
    finds a plugin, read from the file's module imported once per worker; none when there is no file there, and
    None when the path cannot be resolved, importing the file or listing its classes raises or exits, or
    detect-secrets is not installed, which its scans then report."""
    try:
        from detect_secrets.core.plugins.util import (
            get_plugins_from_module,  # pyright: ignore[reportUnknownVariableType]  # detect-secrets is not installed for type checking
        )

        file: Final = path[len("file://") :]
        module: Final = _plugin_module(file) if os.path.isfile(os.path.realpath(file)) else None
        with _exits_as_import_error("while its classes were listed"):
            names: Final[frozenset[str]] = (
                frozenset[str]()
                if module is None
                else frozenset(plugin.__name__ for plugin in get_plugins_from_module(module))  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportUnknownArgumentType]  # detect-secrets is not installed for type checking
            )
    except Exception:  # noqa: BLE001  # importing an admin's plugin file runs their code, which can raise anything; its scans import it again and raise it
        return None
    return names


def _with_bundled_paths(plugins: Iterable[Mapping[str, JsonValue]]) -> Sequence[Mapping[str, JsonValue]]:
    """``plugins`` with each entry passed through `_with_plugin_path`, so the class each entry names loads from
    a plugin file of the guardrail's own that defines it, or else from the bundled file."""
    entries: Final = list(plugins)
    paths: Final = (plugin.get("path") for plugin in entries)
    own_classes: Final = {
        path: _plugin_class_names(path)
        for path in paths
        if isinstance(path, str) and path not in _BUNDLED_PLUGIN_PATHS.values()
    }
    return [_with_plugin_path(plugin, own_classes) for plugin in entries]


def _resolve_detect_secrets_config(
    config: Mapping[str, object] | None,
) -> Mapping[str, object]:
    """Return ``config`` over the bundled default ``plugins_used``, without the
    detectors ``plugins_removed`` names."""
    if not config:
        return _default_detect_secrets_config
    resolved: Final = {
        "plugins_used": _default_detect_secrets_config["plugins_used"],
        **config,
    }
    plugins: Final = _plugin_entries(resolved["plugins_used"])
    if plugins is None:
        return resolved
    if "plugins_removed" not in config:
        return {**resolved, "plugins_used": _with_bundled_paths(plugins.values())}
    try:
        removed_plugins: Final = _REMOVED_PLUGINS.validate_python(config["plugins_removed"])
    except ValidationError:
        verbose_proxy_logger.warning(
            "hide-secrets detect_secrets_config.plugins_removed is not a list of {name: <detector>} entries, so it is ignored"
        )
        return {**resolved, "plugins_used": _with_bundled_paths(plugins.values())}
    removed: Final = frozenset(plugin["name"] for plugin in removed_plugins)
    unknown: Final = removed.difference(plugins)
    if unknown:
        verbose_proxy_logger.warning(
            "hide-secrets detect_secrets_config.plugins_removed names no detector in plugins_used: %s",
            sorted(unknown),
        )
    return {
        **resolved,
        "plugins_used": _with_bundled_paths(plugin for name, plugin in plugins.items() if name not in removed),
    }


_CONFIG_SECTION: Final = "litellm-prompt"

_JSON_STRING: Final = TypeAdapter(str)

_KEY_CONTEXT: Final = 64

# Longest JSON line scanned for a multi-line tool string. Escaping puts the whole string on one line, and
# detect-secrets regexes backtrack across it, so a longer multi-line string is cut into runs of whole lines,
# each scanned as its own JSON line beside the key. Every run holds at least two lines, so the high-entropy
# detectors, which match only a quoted string made wholly of their charset, never judge a lone line.
_JSON_LINE_LIMIT: Final = 4096

# A detector can stop a match inside an escape of a JSON-escaped line, as at the backslash of \".
_CUT_ESCAPE: Final = re.compile(r"(?<=.)\\(?:u[0-9A-Fa-f]{0,3})?\Z", re.DOTALL)

_ASSIGNMENT_LINE: Final = re.compile(r"[^\s\[#;:=][^:=]*[:=]")

_SHELL_ASSIGNMENT: Final = re.compile(r"(?P<key>[^\s\[#;:=](?:[^:=]*[^\s:=])?)=(?P<value>\S+)")

_SHELL_OPERATORS: Final = ";&|"

_SHELL_TRAILER: Final = re.compile(r"\\|#.*|-*\w[\w.-]*=\S*")

_SCAN_SUFFIX: Final = ".py"

# Characters scanned between checks of whether the request gave up, about a quarter second of detect-secrets work.
_SCAN_RUN_CHARS: Final = 32768

# Digests of scan inputs that held no secret, so the history an agent resends every turn is scanned once. 65536
# digests take about 10 MB and hold a few hundred interleaved agent sessions per worker.
_CLEAN_SCAN_CACHE_SIZE: Final = 65536


@contextlib.contextmanager
def _temp_file(text: str) -> Generator[str, None, None]:
    temp_file: Final = tempfile.NamedTemporaryFile(suffix=_SCAN_SUFFIX, delete=False)
    try:
        temp_file.write(text.encode("utf-8"))
        temp_file.close()
        yield temp_file.name
    finally:
        temp_file.close()
        os.remove(temp_file.name)


def _build_plugin_lookup() -> None:
    """Build detect-secrets' process-wide plugin class lookup outside any scan, where no plugin file is
    configured, so the first scan imports each of its plugin files once instead of also building it."""
    from detect_secrets.core.plugins.util import (
        get_mapping_from_secret_type_to_class,  # pyright: ignore[reportUnknownVariableType]  # detect-secrets is not installed for type checking
    )

    get_mapping_from_secret_type_to_class()


def _register_plugin_classes() -> None:
    """Make detect-secrets' process-wide plugin class lookup the one it builds for the
    current settings, since another guardrail's settings may have built or changed it."""
    from detect_secrets.core.plugins.util import (
        get_mapping_from_secret_type_to_class,  # pyright: ignore[reportUnknownVariableType]  # detect-secrets is not installed for type checking
    )
    from detect_secrets.settings import (
        get_settings,  # pyright: ignore[reportUnknownVariableType]  # detect-secrets is not installed for type checking
    )

    lookup: Final = get_mapping_from_secret_type_to_class()  # pyright: ignore[reportUnknownVariableType]  # detect-secrets is not installed for type checking
    paths: Final = tuple(plugin["path"] for plugin in get_settings().plugins.values() if "path" in plugin)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportUnknownArgumentType]  # detect-secrets is not installed for type checking
    classes: Final = _plugin_classes(paths)  # pyright: ignore[reportUnknownArgumentType]  # detect-secrets is not installed for type checking
    if list(lookup.items()) != list(classes.items()):  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # detect-secrets is not installed for type checking
        lookup.clear()  # pyright: ignore[reportUnknownMemberType]  # detect-secrets is not installed for type checking  # rebind-ok: detect-secrets reads plugin classes only from this process-wide dict
        lookup.update(classes)  # pyright: ignore[reportUnknownMemberType]  # detect-secrets is not installed for type checking  # rebind-ok: detect-secrets reads plugin classes only from this process-wide dict


@cache
def _plugin_classes(paths: tuple[str, ...]) -> Mapping[object, object]:
    """detect-secrets' plugin class lookup for the active settings, whose file plugins are `paths` in order, built
    as detect-secrets builds it, once per ordered list of paths, from each plugin file imported once per worker."""
    from detect_secrets import plugins  # pyright: ignore[reportUnknownVariableType]  # detect-secrets is not installed for type checking
    from detect_secrets.core.plugins.util import (
        get_plugins_from_module,  # pyright: ignore[reportUnknownVariableType]  # detect-secrets is not installed for type checking
    )
    from detect_secrets.util.importlib import (
        get_modules_from_package,  # pyright: ignore[reportUnknownVariableType]  # detect-secrets is not installed for type checking
    )

    bundled: Final = map(importlib.import_module, get_modules_from_package(plugins))  # pyright: ignore[reportUnknownArgumentType]  # detect-secrets is not installed for type checking
    files: Final = (path[len("file://") :] for path in paths)
    modules: Final = itertools.chain(bundled, (_plugin_module(file) for file in files))
    classes: Final = itertools.chain.from_iterable(map(get_plugins_from_module, modules))  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]  # detect-secrets is not installed for type checking
    with _exits_as_import_error("while its classes were listed"):
        return MappingProxyType({plugin.secret_type: plugin for plugin in classes})  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportUnknownArgumentType]  # detect-secrets is not installed for type checking


@contextlib.contextmanager
def _exits_as_import_error(when: str) -> Generator[None, None, None]:
    """Run an admin's plugin file code, raising ImportError when it exits or raises a BaseException that is not an
    Exception, so a scan that runs it fails instead of stopping the worker or escaping the handlers around it."""
    try:
        yield
    except Exception:
        raise
    except BaseException as exc:
        raise ImportError(f"a hide-secrets plugin file exited {when}") from exc  # noqa: TRY003  # the one place this is raised; a failed scan reports this message


# Each imported plugin file's module by the file's real path.
_plugin_modules: Final[dict[str, ModuleType]] = {}  # mutable-ok: a cache filled once per plugin file per worker


def _plugin_module(file: str) -> ModuleType:
    """The module of the plugin file at ``file``, imported from ``file`` as detect-secrets imports it, once per
    worker however a plugin path spells the file; ImportError when the file exits on import."""
    from detect_secrets.util.importlib import (
        import_file_as_module,  # pyright: ignore[reportUnknownVariableType]  # detect-secrets is not installed for type checking
    )

    real_file: Final = os.path.realpath(file)
    if real_file in _plugin_modules:
        return _plugin_modules[real_file]
    with _exits_as_import_error("on import"):
        module: Final = import_file_as_module(file)  # pyright: ignore[reportUnknownVariableType]  # detect-secrets is not installed for type checking
    _plugin_modules[real_file] = module  # rebind-ok: a cache filled once per plugin file per worker
    return module  # pyright: ignore[reportUnknownVariableType]  # detect-secrets is not installed for type checking


def _scan_lines(lines: Sequence[str], first_owned_line: int = 1) -> frozenset[tuple[str, str]]:
    from detect_secrets import SecretsCollection

    secrets: Final = SecretsCollection()
    with _temp_file("\n".join(lines)) as path:
        secrets.scan_file(path)

    return frozenset(
        (found_secret.secret_value, found_secret.type)
        for file in secrets.files
        for found_secret in secrets[file]
        if found_secret.secret_value is not None and found_secret.line_number >= first_owned_line  # pyright: ignore[reportUnknownMemberType]  # detect-secrets is not installed for type checking
    )


def _line_runs(lines: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    """Consecutive lines grouped into runs of about ``_SCAN_RUN_CHARS``, so a long text's scan can stop between runs."""
    states: Final = itertools.accumulate(
        (len(line) for line in lines), partial(_next_scan_run, _SCAN_RUN_CHARS), initial=(0, 0)
    )
    run_ids: Final = (state[0] for state in itertools.islice(states, 1, None))
    return tuple(tuple(line for line, _ in run) for _, run in itertools.groupby(zip(lines, run_ids), key=lambda pair: pair[1]))


def _next_scan_run(budget: int, state: tuple[int, int], size: int) -> tuple[int, int]:
    run_id, total = state
    if total and total + size > budget:
        return run_id + 1, size
    return run_id, total + size


def _classify_line(state: tuple[bool, str | None], numbered: tuple[int, str]) -> tuple[bool, str | None]:
    open_option: Final = state[0]
    number, line = numbered
    stripped: Final = line.strip()
    if not stripped or stripped[0] in "#;":
        return open_option, None
    shell_assignment: Final = _SHELL_ASSIGNMENT.match(stripped)
    if shell_assignment is not None:
        return True, f"{shell_assignment['key']}_{number}={shell_assignment['value']}"
    assignment: Final = _ASSIGNMENT_LINE.match(stripped)
    if assignment is not None:
        return True, f"{assignment.group()[:-1].strip()}_{number}{stripped[assignment.end() - 1 :]}"
    if line[0].isspace() and open_option:
        return True, line
    return False, None


def _parseable_lines(text: str) -> Iterator[str]:
    states: Final = itertools.accumulate(enumerate(text.splitlines()), _classify_line, initial=(False, None))
    return (line for _, line in states if line is not None)


def _lone_value(line: str) -> str | None:
    tokens: Final = line.split()
    if not tokens or '"' in tokens[0]:
        return None
    value: Final = tokens[0].rstrip(_SHELL_OPERATORS)
    if len(tokens) == 1 or value != tokens[0] or _SHELL_TRAILER.fullmatch(tokens[1]) is not None:
        return value
    return None


def _quoted_assignments(text: str) -> tuple[str, ...]:
    parser: Final = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str  # pyright: ignore[reportAttributeAccessIssue]  # configparser types optionxform as a method
    parser.read_string(f"[{_CONFIG_SECTION}]\n" + "\n".join(_parseable_lines(text)))
    return tuple(
        f'{key} = "{value}"'
        for section in parser
        for key, values in parser.items(section)
        for line in values.splitlines()
        if (value := _lone_value(line)) is not None
    )


def _json_unescaped(value: str) -> str:
    for candidate in (value, _CUT_ESCAPE.sub("", value)):
        try:
            return _JSON_STRING.validate_json(f'"{candidate}"')
        except ValueError:
            continue
    return value


def _key_context(key: str) -> str:
    return json.dumps(" ".join(key.split()), ensure_ascii=False)[1:-1][-_KEY_CONTEXT:]


def _json_line(context: str | None, text: str) -> str:
    value: Final = json.dumps(text, ensure_ascii=False)
    return value if context is None else f'"{context}": {value}'


def _json_lines(context: str | None, text: str) -> Iterator[str]:
    """Yield ``text`` as one JSON line, or a long multi-line ``text`` as JSON lines of two or more whole lines."""
    line: Final = _json_line(context, text)
    lines: Final = text.splitlines(keepends=True)
    if len(line) <= _JSON_LINE_LIMIT or len(lines) < 2:
        yield line
        return
    budget: Final = _JSON_LINE_LIMIT - len(_json_line(context, ""))
    sizes: Final = (len(json.dumps(part, ensure_ascii=False)) - 2 for part in lines)
    states: Final = itertools.accumulate(sizes, partial(_next_run_state, budget), initial=(0, 0, 0))
    run_ids: Final = (state[0] for state in itertools.islice(states, 1, None))
    runs: Final = tuple(
        tuple(part for part, _ in run) for _, run in itertools.groupby(zip(lines, run_ids), key=lambda pair: pair[1])
    )
    whole_runs: Final = (*runs[:-2], runs[-2] + runs[-1]) if len(runs[-1]) < 2 else runs
    for run in whole_runs:
        yield _json_line(context, "".join(run[:-1]) + run[-1].splitlines()[0])


def _next_run_state(budget: int, state: tuple[int, int, int], size: int) -> tuple[int, int, int]:
    """Advance ``(run id, lines in run, escaped size of run)`` by one line of escaped ``size``."""
    run_id, count, total = state
    if count >= 2 and total + size > budget:
        return run_id + 1, 1, size
    return run_id, count + 1, total + size


def _value_in_texts(value: str, texts: Sequence[str]) -> str | None:
    """Return the detected value as it appears in ``texts``, decoding it when it came from a JSON-escaped key line."""
    candidates: Final = (value, _json_unescaped(value))
    return next((candidate for candidate in candidates if any(candidate in text for text in texts)), None)


class _ENTERPRISE_SecretDetection(CustomGuardrail):
    # Keeps proxied traffic on async_pre_call_hook (the unified apply_guardrail
    # path skips should_run_check and never sees data["prompt"]).
    use_native_lifecycle_hooks: ClassVar[bool] = True

    def __init__(
        self,
        detect_secrets_config: Optional[Mapping[str, object]] = None,
        scan_timeout_seconds: float | None = None,
        scan_timeout_fallback: Literal["fail_closed", "fail_open"] = "fail_closed",
        clean_scan_cache: HideSecretsCleanScanCache | SharedCleanScans | None = None,
        **kwargs,
    ):
        if scan_timeout_seconds is not None and scan_timeout_seconds <= 0:
            raise ValueError("scan_timeout_seconds must be positive")
        self.user_defined_detect_secrets_config = detect_secrets_config
        self._scan_timeout_seconds: Final = scan_timeout_seconds
        self._scan_timeout_fallback: Final = scan_timeout_fallback
        self._detect_secrets_config: Final = _resolve_detect_secrets_config(
            detect_secrets_config
        )
        self._detect_secrets_config_key: Final = json.dumps(self._detect_secrets_config, sort_keys=True, default=str)
        with contextlib.suppress(ModuleNotFoundError):  # without detect-secrets installed each scan raises this
            _build_plugin_lookup()
        self._clean_scans: OrderedDict[bytes, None] = OrderedDict()
        self._clean_scans_lock: Final = threading.Lock()
        self._shared_clean_scans: Final = (
            build_shared_clean_scans(clean_scan_cache)
            if isinstance(clean_scan_cache, HideSecretsCleanScanCache)
            else clean_scan_cache
        )
        self._clean_scan_key_prefix: Final = (
            "" if clean_scan_cache is None else clean_scan_key_prefix(self._detect_secrets_config)
        )
        super().__init__(**kwargs)

    def _is_clean(self, digest: bytes) -> bool:
        with self._clean_scans_lock:
            if digest not in self._clean_scans:
                return False
            self._clean_scans.move_to_end(digest)
            return True

    def _remember_clean(self, digests: Iterable[bytes]) -> None:
        with self._clean_scans_lock:
            for digest in digests:
                self._clean_scans[digest] = None
            while len(self._clean_scans) > _CLEAN_SCAN_CACHE_SIZE:
                self._clean_scans.popitem(last=False)

    def scan_message_for_secrets(self, message_content: str) -> list[dict[str, str]]:
        plan: Final = _scan_plan.get()
        if isinstance(plan, _CollectScanInputs):
            plan.texts.append(message_content)
            return []
        digest: Final = _digest(message_content)
        if isinstance(plan, _UseScanResults) and digest in plan.findings:
            return [dict(secret) for secret in plan.findings[digest]]
        return [dict(secret) for secret in self._scan(message_content, digest) or ()]

    def _scan(self, text: str, digest: bytes, abandoned: Callable[[], bool] = lambda: False) -> _Findings | None:
        """The secrets in ``text``, or None when ``abandoned`` turned true before the last run of its lines.

        Each run after the first is scanned behind the last line of the run before it, whose findings are dropped
        there, so an allowlist pragma on a line's previous line still applies across runs."""
        if self._is_clean(digest):
            return ()
        runs: Final = _line_runs((*text.splitlines(), *_quoted_assignments(text)))
        found: Final = tuple(
            self._scan_run(run if index == 0 else (runs[index - 1][-1], *run), 1 if index == 0 else 2, abandoned)
            for index, run in enumerate(runs)
        )
        if any(run is None for run in found):
            return None
        secrets: Final = frozenset(itertools.chain.from_iterable(run for run in found if run is not None))
        if not secrets:
            self._remember_clean((digest,))
        return tuple(
            {"type": secret_type, "value": value}
            for value, secret_type in sorted(secrets, key=lambda pair: (-len(pair[0]), pair[1], pair[0]))
        )

    def _scan_run(
        self, lines: Sequence[str], first_owned_line: int, abandoned: Callable[[], bool]
    ) -> frozenset[tuple[str, str]] | None:
        if abandoned():
            return None
        with _detect_secrets_settings.using(
            self._detect_secrets_config_key, self._detect_secrets_config, abandoned
        ) as acquired:
            if not acquired or abandoned():
                return None
            return _scan_lines(lines) if first_owned_line == 1 else _scan_lines(lines, first_owned_line)

    def _scan_texts(self, texts: Mapping[bytes, str], budget: _ScanBudget) -> _ScanOutcome:
        """Scan each text in the scan thread, stopping between runs of lines once the request gave up on it."""
        abandoned: Final = budget.abandoned_after(_scan_clock())
        scanned: Final = tuple((digest, self._scan(text, digest, abandoned)) for digest, text in texts.items())
        finished: Final = {digest: findings for digest, findings in scanned if findings is not None}
        return _ScanOutcome(
            findings=MappingProxyType(finished), complete=len(finished) == len(scanned) and not abandoned()
        )

    def _share_clean(self, scan: "asyncio.Future[_ScanOutcome]") -> None:
        """Share every text the scan finished clean, also when its request already timed out or was cancelled,
        so a retry on another worker or pod does not scan it again."""
        if self._shared_clean_scans is None or scan.cancelled() or scan.exception() is not None:
            return
        self._shared_clean_scans.share(
            self._clean_scan_key_prefix, (digest for digest, findings in scan.result().findings.items() if not findings)
        )

    def _on_scan_timeout(self) -> None:
        if self._scan_timeout_fallback == "fail_open":
            verbose_proxy_logger.critical(
                "Hide secrets scan did not finish within %gs and scan_timeout_fallback is fail_open, "
                "so the request was forwarded without redaction. guardrail_name=%s",
                self._scan_timeout_seconds,
                self.guardrail_name,
            )
            _scan_timed_out.set(True)
            return
        _scan_timed_out.set(True)
        raise GuardrailRaisedException(
            guardrail_name=self.guardrail_name or GUARDRAIL_NAME,
            message=(
                f"Hide secrets scan did not finish within {self._scan_timeout_seconds:g} seconds, "
                "so the request was refused rather than forwarded unscanned."
            ),
            status_code=503,
        )

    async def _redact(self, redact: Callable[[], _T]) -> _T | None:
        """Run ``redact`` with every scan it needs done in the scan thread. Returns None when the scan ran out
        of time under fail_open, leaving what ``redact`` rewrites as it came. In parallel mode the scan stays
        inline, so guardrails running beside this one cannot read the request before it is redacted."""
        if self.run_in_parallel:
            return redact()
        collected: Final = _CollectScanInputs(texts=[])
        with _planned(collected):
            _ = redact()
        texts: Final = MappingProxyType({_digest(text): text for text in collected.texts})
        unknown: Final = tuple(digest for digest in texts if not self._is_clean(digest))
        budget: Final = _ScanBudget(stop=threading.Event(), limit=self._scan_timeout_seconds)
        try:
            shared: Final = (
                frozenset[bytes]()
                if self._shared_clean_scans is None
                else await self._shared_clean_scans.clean(self._clean_scan_key_prefix, unknown)
            )
        except asyncio.CancelledError:
            uncached: Final = self._start_scan(MappingProxyType({digest: texts[digest] for digest in unknown}), budget)
            await self._finish_after_cancel(redact, texts, uncached[0], budget)
            raise
        self._remember_clean(shared)
        to_scan: Final = MappingProxyType({digest: texts[digest] for digest in unknown if digest not in shared})
        if not to_scan:
            return self._finish(redact, texts, MappingProxyType({}))
        scan, started = self._start_scan(to_scan, budget)
        try:
            _ = await started.wait()
            scanned: Final = await asyncio.wait_for(asyncio.shield(scan), timeout=self._scan_timeout_seconds)
        except asyncio.TimeoutError:
            budget.stop.set()
            return self._on_scan_timeout()
        except asyncio.CancelledError:
            await self._finish_after_cancel(redact, texts, scan, budget)
            raise
        if not scanned.complete:
            return self._on_scan_timeout()
        return self._finish(redact, texts, scanned.findings)

    def _start_scan(
        self, to_scan: Mapping[bytes, str], budget: _ScanBudget
    ) -> "tuple[asyncio.Future[_ScanOutcome], asyncio.Event]":
        loop: Final = asyncio.get_running_loop()
        started: Final = asyncio.Event()

        def scan_once_started() -> _ScanOutcome:
            _ = loop.call_soon_threadsafe(started.set)
            return self._scan_texts(to_scan, budget)

        lane: Final = _small_scans if sum(map(len, to_scan.values())) <= _SMALL_SCAN_CHARS else _large_scans
        scan: Final = loop.run_in_executor(lane, contextvars.copy_context().run, scan_once_started)
        scan.add_done_callback(self._share_clean)
        return scan, started

    async def _finish_after_cancel(
        self,
        redact: Callable[[], object],
        texts: Mapping[bytes, str],
        scan: "asyncio.Future[_ScanOutcome]",
        budget: _ScanBudget,
    ) -> None:
        """A cancelled request is still logged, so it finishes redacting before the cancellation surfaces."""
        with contextlib.suppress(Exception):
            late: Final = await asyncio.shield(scan)
            if late.complete:
                _ = self._finish(redact, texts, late.findings)
        budget.stop.set()

    def _finish(self, redact: Callable[[], _T], texts: Mapping[bytes, str], scanned: Mapping[bytes, _Findings]) -> _T:
        with _planned(_UseScanResults(findings={**dict.fromkeys(texts, ()), **scanned})):
            return redact()

    def redact_text(self, text: str, source: str = "message") -> str:
        """Replace every detected secret in ``text`` with ``[REDACTED]`` and
        tally the detected types into the per-invocation masked-entity count."""
        detected_secrets = self.scan_message_for_secrets(text)
        if not detected_secrets:
            return text
        counts = _masked_entity_count.get()
        if counts is not None:
            for secret in detected_secrets:
                counts[secret["type"]] = counts.get(secret["type"], 0) + 1
        secret_types: Final = sorted(
            dict.fromkeys(secret["type"] for secret in detected_secrets)
        )
        verbose_proxy_logger.warning(
            "Detected and redacted secrets in %s: %s", source, secret_types
        )
        pattern: Final = re.compile(
            "|".join(re.escape(secret["value"]) for secret in detected_secrets)
        )
        return pattern.sub("[REDACTED]", text)

    def redact_tool_payload(self, payload: JsonValue) -> JsonValue:
        """Redact secrets in a tool payload's string values, scanning each value alone and as its JSON lines."""
        return self._redact_json(payload, rewrite_keys=False)

    def redact_json_input(self, payload: JsonValue) -> JsonValue:
        return self._redact_json(payload, rewrite_keys=True)

    def _redact_json(self, payload: JsonValue, *, rewrite_keys: bool) -> JsonValue:
        fields: Final = tuple(iter_tool_json_fields(payload))
        keys: Final = tuple(iter_json_keys(payload)) if rewrite_keys else ()
        texts: Final = (*(text for _, text in fields), *keys)
        contexts: Final = {key: _key_context(key) for key in {key for key, _ in fields if key is not None}}
        keyed: Final = tuple(
            itertools.chain.from_iterable(
                _json_lines(None if key is None else contexts[key], text) for key, text in fields
            )
        )
        detected: Final = tuple(
            {**secret, "value": value}
            for secret in self.scan_message_for_secrets("\n".join((*texts, *keyed)))
            if (value := _value_in_texts(secret["value"], texts)) is not None
        )
        if not detected:
            return payload
        counts: Final = _masked_entity_count.get()
        if counts is not None:
            for secret in detected:
                counts[secret["type"]] = counts.get(secret["type"], 0) + 1
        verbose_proxy_logger.warning(
            "Detected and redacted secrets in %s: %s",
            "JSON input" if rewrite_keys else "tool payload",
            sorted(dict.fromkeys(secret["type"] for secret in detected)),
        )
        values: Final = sorted({secret["value"] for secret in detected}, key=len, reverse=True)
        pattern: Final = re.compile("|".join(re.escape(value) for value in values))
        return map_tool_json_text(payload, lambda text: pattern.sub("[REDACTED]", text), rewrite_keys=rewrite_keys)

    async def should_run_check(self, user_api_key_dict: UserAPIKeyAuth) -> bool:
        if user_api_key_dict.permissions is not None:
            if GUARDRAIL_NAME in user_api_key_dict.permissions:
                if user_api_key_dict.permissions[GUARDRAIL_NAME] is False:
                    return False

        return True

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> GenericGuardrailAPIInputs:
        """Unified-interface entrypoint, used by /guardrails/apply_guardrail
        (the UI test playground). Proxied traffic keeps using
        ``async_pre_call_hook``, see ``use_native_lifecycle_hooks``."""
        texts = inputs.get("texts")
        if not texts or not any(texts):
            return inputs
        _masked_entity_count.set({})
        _scan_timed_out.set(False)
        redacted: Final = await self._redact(lambda: [self.redact_text(text) for text in texts])
        return inputs if redacted is None else {**inputs, "texts": redacted}

    def _redact_request(self, data: dict[str, object], *, skip_tool_message: bool) -> int:
        return walk_user_text(
            data,
            self.redact_text,
            self.redact_tool_payload,
            skip_tool_message=skip_tool_message,
            visit_json=self.redact_json_input,
        ) + self._redact_prompt(data)

    def _redact_prompt(self, data: dict[str, object]) -> int:
        """Redact ``data["prompt"]`` (the text-completion shape, which
        ``walk_user_text`` does not cover) and return how many non-empty
        strings were inspected."""
        prompt = data.get("prompt")
        if isinstance(prompt, str):
            if not prompt:
                return 0
            data["prompt"] = self.redact_text(prompt, source="prompt")
            return 1
        if isinstance(prompt, list):
            data["prompt"] = [
                self.redact_text(item, source="prompt")
                if isinstance(item, str) and item
                else item
                for item in prompt
            ]
            return sum(1 for item in prompt if isinstance(item, str) and item)
        return 0

    #### CALL HOOKS - proxy only ####
    @log_guardrail_information
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: str,  # "completion", "embeddings", "image_generation", "moderation"
    ):
        _masked_entity_count.set(None)
        _scan_timed_out.set(False)
        if await self.should_run_check(user_api_key_dict) is False:
            return

        _masked_entity_count.set({})

        # Covers multimodal list content + Responses-API input.
        inspected: Final = await self._redact(
            partial(self._redact_request, data, skip_tool_message=effective_skip_tool_message_for_guardrail(self))
        )

        if not inspected:
            # Image-only, empty-text, and unsupported payloads inspected
            # nothing, so recording "allow" would count a run that never
            # looked at any content.
            _masked_entity_count.set(None)

        return

    def _process_response(
        self,
        response: Optional[dict],
        request_data: dict,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        duration: Optional[float] = None,
        event_type: Optional[GuardrailEventHooks] = None,
        original_inputs: Optional[Mapping[str, object]] = None,
    ):
        """Record allow/mask plus the masked-entity tally for a completed run.

        Records nothing when the guardrail inspected nothing (opted-out key,
        empty inputs) or when the instance has no guardrail_name (legacy
        ``litellm_settings.callbacks`` deployments, which predate guardrail
        telemetry and stay without it).
        """
        counts = _masked_entity_count.get()
        _masked_entity_count.set(None)
        timed_out: Final = _scan_timed_out.get()
        _scan_timed_out.set(False)
        if (counts is None and not timed_out) or self.guardrail_name is None:
            return response
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response=(
                f"scan passed scan_timeout_seconds={self._scan_timeout_seconds:g}, "
                "request forwarded without redaction (scan_timeout_fallback: fail_open)"
                if timed_out
                else "mask"
                if counts
                else "allow"
            ),
            request_data=request_data,
            guardrail_status="guardrail_failed_to_respond" if timed_out else "success",
            duration=duration,
            start_time=start_time,
            end_time=end_time,
            event_type=event_type,
            guardrail_provider=GUARDRAIL_PROVIDER,
            masked_entity_count=None if timed_out else counts,
        )
        return response

    def _process_error(
        self,
        e: Exception,
        request_data: dict,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        duration: Optional[float] = None,
        event_type: Optional[GuardrailEventHooks] = None,
    ):
        """Label the failed run with this guardrail's provider so error rows
        group with the successful ones in the monitor. Nameless legacy
        instances record nothing, matching ``_process_response``."""
        _masked_entity_count.set(None)
        timed_out: Final = _scan_timed_out.get()
        _scan_timed_out.set(False)
        if self.guardrail_name is None:
            raise e
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response=e,
            request_data=request_data,
            guardrail_status=(
                "guardrail_intervened"
                if self._is_guardrail_intervention(e) and not timed_out
                else "guardrail_failed_to_respond"
            ),
            duration=duration,
            start_time=start_time,
            end_time=end_time,
            event_type=event_type,
            guardrail_provider=GUARDRAIL_PROVIDER,
        )
        raise e
