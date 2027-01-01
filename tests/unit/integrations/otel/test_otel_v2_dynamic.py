"""Per-request multi-tenant credential routing (V1 parity)."""

import base64
import logging
from typing import Final

import pytest
from opentelemetry.trace import NoOpTracer

from litellm.integrations.otel.model.config import ExporterSpec, OpenTelemetryV2Config
from litellm.integrations.otel.plumbing.providers import parse_headers
from litellm.integrations.otel.plumbing.routing import TenantTracerCache
from litellm.integrations.otel.presets import (
    DYNAMIC_HEADERS_BY_CALLBACK,
    dynamic_otlp_endpoint,
    dynamic_otlp_headers,
    project_routing_headers,
)


def _cache(callback_name, exporters=None):
    # A credential-routing callback always contributes an owned OTLP exporter
    # from its preset, so default the fixture to one (a simple processor, no
    # background flush thread); otherwise its dynamic credentials have nowhere
    # to stamp and the route stays on the default tracer.
    if exporters is None:
        owned = (
            [ExporterSpec(kind="otlp_http", owner=callback_name, use_simple_processor=True)]
            if callback_name in DYNAMIC_HEADERS_BY_CALLBACK
            else []
        )
        exporters = [ExporterSpec(kind="in_memory"), *owned]
    cfg = OpenTelemetryV2Config(exporters=exporters)
    return TenantTracerCache(cfg, callback_name, "litellm")


# --- header builders mirror the V1 construct_dynamic_otel_headers overrides --- #


def test_arize_dynamic_headers():
    headers = dynamic_otlp_headers("arize", {"arize_space_id": "S", "arize_api_key": "K"})
    assert headers == {"arize-space-id": "S", "api_key": "K"}


def test_arize_space_key_overrides_space_id():
    headers = dynamic_otlp_headers("arize", {"arize_space_id": "S", "arize_space_key": "SK"})
    assert headers == {"arize-space-id": "SK"}


@pytest.mark.parametrize(
    ("callback", "params", "expected"),
    [
        ("arize", {"arize_space_key": 789, "arize_api_key": 456}, {"arize-space-id": "789", "api_key": "456"}),
        ("newrelic", {"newrelic_api_key": 456}, {"api-key": "456"}),
        ("signoz", {"signoz_ingestion_key": 456}, {"signoz-ingestion-key": "456"}),
    ],
)
def test_non_text_dynamic_credentials_are_sent_as_their_text(callback, params, expected):
    assert dynamic_otlp_headers(callback, params) == expected


@pytest.mark.parametrize(
    ("callback", "params"),
    [
        ("mixpanel", {"mixpanel_project_token": 456}),
        ("mixpanel", {"mixpanel_project_token": "tok", "mixpanel_region": 1}),
        ("newrelic", {"newrelic_api_key": "k", "newrelic_region": 1}),
        ("signoz", {"signoz_ingestion_endpoint": 456, "signoz_ingestion_key": "k"}),
    ],
)
def test_non_text_routing_params_refuse_to_route_instead_of_falling_back(callback, params):
    with pytest.raises(TypeError):
        dynamic_otlp_endpoint(callback, params)


@pytest.mark.parametrize(
    ("callback", "params"),
    [
        ("arize", {"arize_api_key": [1]}),
        ("arize", {"arize_space_key": {"a": 1}}),
        ("newrelic", {"newrelic_api_key": [1]}),
        ("signoz", {"signoz_ingestion_key": [1]}),
        ("weave_otel", {"wandb_api_key": "w", "weave_project_id": [1]}),
    ],
)
def test_list_or_dict_dynamic_credentials_build_no_tenant_tracer(callback, params):
    with pytest.raises(TypeError):
        _cache(callback).route_for(NoOpTracer(), params)


@pytest.mark.parametrize(
    ("callback", "params", "expected_auth_text"),
    [
        ("langfuse_otel", {"langfuse_public_key": {"a": 1}, "langfuse_secret_key": "sk"}, b"{'a': 1}:sk"),
        ("langfuse_otel", {"langfuse_public_key": "pk", "langfuse_secret_key": [1]}, b"pk:[1]"),
        ("weave_otel", {"wandb_api_key": [1]}, b"api:[1]"),
    ],
)
def test_langfuse_and_weave_send_list_or_dict_keys_as_their_text(callback, params, expected_auth_text):
    headers = dynamic_otlp_headers(callback, params)
    assert headers is not None
    assert headers["Authorization"] == "Basic " + base64.b64encode(expected_auth_text).decode()
    _cache(callback).route_for(NoOpTracer(), params)


@pytest.mark.parametrize(
    ("callback", "params"),
    [
        ("arize", {"arize_api_key": [1]}),
        ("arize", {"arize_space_key": {"a": 1}}),
        ("newrelic", {"newrelic_api_key": {"a": 1}}),
        ("weave_otel", {"wandb_api_key": "w", "weave_project_id": [1]}),
    ],
)
def test_list_or_dict_credentials_without_an_owned_otlp_exporter_stay_on_the_default_tracer(
    callback, params, caplog
):
    cache = _cache(callback, exporters=[ExporterSpec(kind="in_memory")])
    default = NoOpTracer()
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        routed = cache.route_for(default, params)
    assert routed.tracer is default
    assert routed.detached is False
    assert "request carries dynamic credentials" in caplog.text


@pytest.mark.parametrize(
    ("callback", "params", "expected_header"),
    [
        ("arize", {"arize_api_key": b"K"}, "api_key=b'K'"),
        ("arize", {"arize_space_key": b"S"}, "arize-space-id=b'S'"),
        ("newrelic", {"newrelic_api_key": b"K"}, "api-key=b'K'"),
        ("signoz", {"signoz_ingestion_key": b"K"}, "signoz-ingestion-key=b'K'"),
        ("weave_otel", {"wandb_api_key": "w", "weave_project_id": b"P"}, "project_id=b'P'"),
    ],
)
def test_bytes_dynamic_credentials_reach_the_exporter_as_their_text(callback, params, expected_header):
    cache = _cache(callback)
    routed = cache.route_for(NoOpTracer(), params)
    assert routed.detached is True
    owned = next(e for e in cache._routed_config(dynamic_otlp_headers(callback, params), {}).exporters if e.owner)
    assert expected_header in owned.headers.split(",")
    cache.release(routed.provider)


def test_signoz_off_allowlist_endpoint_drops_a_list_key_and_keeps_the_default_tracer(monkeypatch):
    import litellm

    monkeypatch.setattr(litellm, "provider_url_destination_allowed_hosts", [])
    params = {"signoz_ingestion_endpoint": "http://169.254.169.254/v1/traces", "signoz_ingestion_key": [1]}
    assert dynamic_otlp_headers("signoz", params) is None
    default = NoOpTracer()
    routed = _cache("signoz").route_for(default, params)
    assert routed.tracer is default
    assert routed.detached is False


def test_langfuse_dynamic_headers_need_both_keys():
    assert dynamic_otlp_headers("langfuse_otel", {"langfuse_public_key": "pk"}) is None
    headers = dynamic_otlp_headers("langfuse_otel", {"langfuse_public_key": "pk", "langfuse_secret_key": "sk"})
    assert headers is not None and "Authorization" in headers


def test_langfuse_dynamic_headers_carry_v4_ingestion_version():
    headers = dynamic_otlp_headers("langfuse_otel", {"langfuse_public_key": "pk", "langfuse_secret_key": "sk"})
    expected_auth = "Basic " + base64.b64encode(b"pk:sk").decode()
    assert headers == {
        "Authorization": expected_auth,
        "x-langfuse-ingestion-version": "4",
    }


def test_weave_dynamic_headers():
    headers = dynamic_otlp_headers("weave_otel", {"wandb_api_key": "w", "weave_project_id": "p"})
    assert headers is not None
    assert "Authorization" in headers and headers["project_id"] == "p"


def test_non_participating_callbacks_have_no_routing():
    # Phoenix subclasses the base in V1 (no override) → no dynamic routing.
    assert dynamic_otlp_headers("arize_phoenix", {"arize_api_key": "K"}) is None
    assert dynamic_otlp_headers("langtrace", {"arize_api_key": "K"}) is None
    assert dynamic_otlp_headers(None, {"arize_api_key": "K"}) is None


def test_no_dynamic_params_is_no_routing():
    assert dynamic_otlp_headers("arize", None) is None
    assert dynamic_otlp_headers("arize", {}) is None


# --- TenantTracerCache routes + caches a TracerProvider per credential set --- #


def test_provider_cached_per_credential_set():
    cache = _cache("arize")
    default = NoOpTracer()
    creds_a = {"arize_space_id": "S", "arize_api_key": "K"}
    creds_b = {"arize_space_id": "S2", "arize_api_key": "K2"}

    cache.route_for(default, creds_a)
    cache.route_for(default, creds_a)  # same set → reuse, no new provider
    assert len(cache._providers) == 1
    cache.route_for(default, creds_b)  # new set → new provider
    assert len(cache._providers) == 2


def test_provider_cache_is_bounded_and_evicts_lru(monkeypatch):
    # The cache key derives from request-supplied dynamic credentials, so it
    # must be bounded — an unbounded cache lets a caller spawn one provider (and
    # its background exporter thread) per unique credential set. On overflow the
    # least-recently-used provider is evicted and shut down.
    from litellm.integrations.otel.plumbing import routing as routing_mod

    monkeypatch.setattr(routing_mod, "_MAX_CACHED_PROVIDERS", 2)
    shut_down = []
    monkeypatch.setattr(routing_mod, "_shutdown_provider", lambda p: shut_down.append(p))

    cache = _cache("arize")
    default = NoOpTracer()

    def creds(space):
        return {"arize_space_id": space, "arize_api_key": "K"}

    # route_for returns a held provider; release models the span closing.
    cache.release(cache.route_for(default, creds("1")).provider)
    cache.release(cache.route_for(default, creds("2")).provider)
    cache.release(cache.route_for(default, creds("1")).provider)  # touch "1" → "2" is now LRU
    cache.release(cache.route_for(default, creds("3")).provider)  # overflow → evict "2"

    assert len(cache._providers) == 2
    assert len(shut_down) == 1  # exactly the evicted provider was shut down


def test_no_dynamic_params_uses_default_tracer():
    cache = _cache("arize")
    default = NoOpTracer()
    assert cache.route_for(default, {}).tracer is default
    assert cache._providers == {}


def test_non_participating_callback_uses_default_tracer():
    cache = _cache("arize_phoenix")
    default = NoOpTracer()
    assert cache.route_for(default, {"arize_api_key": "K"}).tracer is default
    assert cache._providers == {}


def test_dynamic_headers_applied_to_otlp_exporter_only():
    cache = _cache(
        "arize",
        exporters=[
            ExporterSpec(kind="otlp_http", owner="arize"),
            ExporterSpec(kind="in_memory", owner="arize"),
        ],
    )
    new_cfg = cache._routed_config({"arize-space-id": "S", "api_key": "K"}, {})
    otlp, in_mem = new_cfg.exporters
    assert otlp.headers == "arize-space-id=S,api_key=K"
    assert in_mem.headers is None  # console/in_memory left untouched


def test_dynamic_headers_do_not_leak_to_other_owners_exporter():
    """A tenant's Arize credentials must never be stamped onto a co-configured
    exporter owned by a different backend (a self-hosted collector, Langfuse).

    Regression for the cross-backend credential leak: the header rewrite used
    to hit every OTLP exporter, so one request carrying a team's Arize key
    clobbered the base collector's and Langfuse's headers with that key.
    """
    cache = _cache(
        "arize",
        exporters=[
            ExporterSpec(
                kind="otlp_http",
                endpoint="http://self-hosted-collector:4318",
                headers="x=base-collector",
                owner=None,
            ),
            ExporterSpec(
                kind="otlp_http",
                endpoint="https://cloud.langfuse.com/api/public/otel",
                headers="Authorization=Basic base-langfuse",
                owner="langfuse_otel",
            ),
            ExporterSpec(
                kind="otlp_grpc",
                endpoint="https://otlp.arize.com/v1",
                headers="space_id=base,api_key=base",
                owner="arize",
            ),
        ],
    )
    new_cfg = cache._routed_config({"arize-space-id": "TEAMX", "api_key": "TEAMX_KEY"}, {})
    by_owner = {e.owner: e.headers for e in new_cfg.exporters}
    assert by_owner["arize"] == "arize-space-id=TEAMX,api_key=TEAMX_KEY"
    assert by_owner[None] == "x=base-collector"
    assert by_owner["langfuse_otel"] == "Authorization=Basic base-langfuse"


# --- per-request Phoenix project routing from trusted key/team config --- #


def _phoenix_cache(kind="otlp_http"):
    return _cache(
        "arize_phoenix",
        exporters=[
            ExporterSpec(
                kind=kind,
                endpoint="http://phoenix:6006",
                headers="Authorization=Bearer phoenix-key",
                owner="arize_phoenix",
            ),
        ],
    )


def test_phoenix_project_headers_precedence_and_blanks():
    assert project_routing_headers("arize_phoenix", {"phoenix_project_name": "team-proj"}) == {
        "x-project-name": "team-proj"
    }
    assert project_routing_headers(
        "arize_phoenix",
        {"phoenix_project_name_override": "override", "phoenix_project_name": "base"},
    ) == {"x-project-name": "override"}
    assert project_routing_headers("arize_phoenix", {"phoenix_project_name": "   "}) == {}
    assert project_routing_headers("arize_phoenix", None) == {}
    # Only Phoenix participates in project routing.
    assert project_routing_headers("arize", {"phoenix_project_name": "p"}) == {}


def test_project_header_appends_and_preserves_phoenix_auth():
    """Regression: routing to a project must not drop the preset's static
    ``Authorization`` header — a replace would break Phoenix auth entirely."""
    cache = _phoenix_cache()
    cfg = cache._routed_config({}, {"x-project-name": "team-proj"})
    (spec,) = cfg.exporters
    parsed = parse_headers(spec.headers)
    assert parsed["authorization"] == "Bearer phoenix-key"
    assert parsed["x-project-name"] == "team-proj"


def test_project_name_with_header_separators_round_trips():
    cache = _phoenix_cache()
    cfg = cache._routed_config({}, {"x-project-name": "my proj, prod=1"})
    (spec,) = cfg.exporters
    parsed = parse_headers(spec.headers)
    assert parsed["x-project-name"] == "my proj, prod=1"
    assert parsed["authorization"] == "Bearer phoenix-key"


def test_project_header_does_not_touch_other_exporters():
    cache = _cache(
        "arize_phoenix",
        exporters=[
            ExporterSpec(
                kind="otlp_http",
                endpoint="http://collector:4318",
                headers="x=base-collector",
                owner=None,
            ),
            ExporterSpec(
                kind="otlp_http",
                endpoint="http://phoenix:6006",
                headers="Authorization=Bearer phoenix-key",
                owner="arize_phoenix",
            ),
        ],
    )
    cfg = cache._routed_config({}, {"x-project-name": "team-proj"})
    by_owner = {e.owner: e.headers for e in cfg.exporters}
    assert by_owner[None] == "x=base-collector"
    assert parse_headers(by_owner["arize_phoenix"])["x-project-name"] == "team-proj"


def test_provider_cached_per_project():
    cache = _phoenix_cache()
    default = NoOpTracer()
    routed = cache.route_for(default, None, {"phoenix_project_name": "proj-a"})
    assert routed.tracer is not default
    assert routed.detached is True  # project spans must root their own trace
    cache.route_for(default, None, {"phoenix_project_name": "proj-a"})
    assert len(cache._providers) == 1
    cache.route_for(default, None, {"phoenix_project_name": "proj-b"})
    assert len(cache._providers) == 2
    for provider in cache._providers.values():
        provider.shutdown()


def test_client_dynamic_params_cannot_choose_phoenix_project():
    # ``StandardCallbackDynamicParams`` is populated from client-supplied
    # request metadata; the project may only come from server-set key/team
    # config (the ``auth_metadata`` argument).
    cache = _phoenix_cache()
    default = NoOpTracer()
    assert cache.route_for(default, {"phoenix_project_name": "attacker"}).tracer is default
    assert cache.route_for(default, {"phoenix_project_name_override": "attacker"}).tracer is default
    assert cache._providers == {}


def test_auth_metadata_without_project_uses_default_tracer():
    cache = _phoenix_cache()
    default = NoOpTracer()
    assert cache.route_for(default, None, {"logging_setting": "x"}).tracer is default
    assert cache._providers == {}


def test_grpc_exporter_gets_no_project_routing():
    # ``x-project-name`` is only honored on the OTLP/HTTP endpoint, so a
    # gRPC-only Phoenix exporter stays on the default project (warned once).
    cache = _phoenix_cache(kind="otlp_grpc")
    default = NoOpTracer()
    assert cache.route_for(default, None, {"phoenix_project_name": "proj"}).tracer is default
    assert cache._providers == {}
    assert cache._warned_project_unroutable is True


def test_eviction_defers_shutdown_while_a_span_is_open(monkeypatch):
    # An LLM span opened at pre_call stays open until the close callback; LRU
    # eviction in that window must not stop the provider's processors, or the
    # span is silently dropped at end instead of exported. route_for itself
    # takes the hold, atomically with the cache update, so a concurrent
    # eviction can never shut a just-selected provider down before the caller
    # records its span.
    from litellm.integrations.otel.plumbing import routing as routing_mod

    monkeypatch.setattr(routing_mod, "_MAX_CACHED_PROVIDERS", 1)
    shut_down = []
    monkeypatch.setattr(routing_mod, "_shutdown_provider", lambda p: shut_down.append(p))
    cache = _cache("arize")
    default = NoOpTracer()

    route_a = cache.route_for(default, {"arize_space_id": "A", "arize_api_key": "K"})
    assert route_a.provider is not None
    cache.route_for(default, {"arize_space_id": "B", "arize_api_key": "K"})  # evicts A
    assert shut_down == []  # deferred: A is still held by route_a
    cache.release(route_a.provider)
    assert shut_down == [route_a.provider]


def test_retired_providers_are_capped(monkeypatch):
    # Retiring an evicted provider keeps it, and its exporter thread, alive
    # while a span is open, so retirees need a cap of their own: a caller
    # cycling unique credential sets across calls that never close would
    # otherwise pin one live provider per open call, far past the cache bound.
    # Past the cap the stalest retiree is shut down and its later release is a
    # no-op, while the ones still within the cap keep draining.
    from litellm.integrations.otel.plumbing import routing as routing_mod

    monkeypatch.setattr(routing_mod, "_MAX_CACHED_PROVIDERS", 1)
    monkeypatch.setattr(routing_mod, "_MAX_RETIRED_PROVIDERS", 2)
    shut_down = []
    monkeypatch.setattr(routing_mod, "_shutdown_provider", lambda p: shut_down.append(p))
    cache = _cache("arize")
    default = NoOpTracer()

    # Every route stays held (no release), so each one evicts and retires its
    # predecessor instead of shutting it down.
    routes = [cache.route_for(default, {"arize_space_id": str(i), "arize_api_key": "K"}) for i in range(5)]

    assert len(cache._providers) == 1
    assert len(cache._retired) == 2  # capped, not one retiree per open call
    assert shut_down == [routes[0].provider, routes[1].provider]

    cache.release(routes[0].provider)  # already shut down: no second shutdown
    assert shut_down == [routes[0].provider, routes[1].provider]
    cache.release(routes[2].provider)  # still draining: drains and shuts down
    assert shut_down[-1] is routes[2].provider


def test_release_without_eviction_keeps_provider_alive(monkeypatch):
    from litellm.integrations.otel.plumbing import routing as routing_mod

    shut_down = []
    monkeypatch.setattr(routing_mod, "_shutdown_provider", lambda p: shut_down.append(p))
    cache = _cache("arize")
    route = cache.route_for(NoOpTracer(), {"arize_space_id": "A", "arize_api_key": "K"})
    cache.release(route.provider)
    assert shut_down == []  # still cached, never retired
    cache.release(None)  # default-route release is a no-op


# --- per-request service.name routing from trusted key/team config --- #


def test_tenant_service_name_precedence_and_blanks():
    from litellm.integrations.otel.plumbing.routing import tenant_service_name

    assert tenant_service_name({"otel_service_name": "team-svc"}) == "team-svc"
    assert tenant_service_name({"otel_service_name_override": "override", "otel_service_name": "base"}) == "override"
    assert tenant_service_name({"otel_service_name": "   "}) is None
    assert tenant_service_name({"logging_setting": "x"}) is None
    assert tenant_service_name(None) is None


def test_key_override_survives_team_metadata_merge():
    from litellm.integrations.otel.plumbing.routing import tenant_service_name

    # Request setup merges team metadata over key metadata (last writer wins),
    # so a key keeps its own destination via ``otel_service_name_override``,
    # which a team defining only ``otel_service_name`` never touches.
    merged = {"otel_service_name_override": "key-svc"}
    merged.update({"otel_service_name": "team-svc"})
    assert tenant_service_name(merged) == "key-svc"


def test_provider_cached_per_service_name():
    cache = _cache("otel")
    default = NoOpTracer()
    routed = cache.route_for(default, None, {"otel_service_name": "payments-gateway"})
    assert routed.tracer is not default
    assert routed.detached is False  # stays parented into the request trace
    assert routed.provider is not None
    assert routed.provider.resource.attributes["service.name"] == "payments-gateway"
    cache.route_for(default, None, {"otel_service_name": "payments-gateway"})
    assert len(cache._providers) == 1
    cache.route_for(default, None, {"otel_service_name": "search-gateway"})
    assert len(cache._providers) == 2
    for provider in cache._providers.values():
        provider.shutdown()


def test_service_name_routed_span_carries_team_service_name(monkeypatch):
    # The artifact the exporter receives: the finished span's Resource must
    # carry the team's service.name, not the env-configured default.
    monkeypatch.setenv("OTEL_SERVICE_NAME", "proxy-default")
    cache = _cache("otel")
    default = NoOpTracer()
    route = cache.route_for(default, None, {"otel_service_name": "payments-gateway"})
    with route.tracer.start_as_current_span("chat gpt-4o-mini") as span:
        pass
    assert span.resource.attributes["service.name"] == "payments-gateway"
    cache.release(route.provider)

    unrouted = cache.route_for(default, None, {"logging_setting": "x"})
    assert unrouted.tracer is default  # env fallback: no scoped provider built


def test_client_dynamic_params_cannot_choose_service_name():
    # ``StandardCallbackDynamicParams`` is populated from client-supplied
    # request metadata; the service name may only come from server-set
    # key/team config (the ``auth_metadata`` argument).
    cache = _cache("otel")
    default = NoOpTracer()
    assert cache.route_for(default, {"otel_service_name": "attacker"}).tracer is default
    assert cache.route_for(default, {"otel_service_name_override": "attacker"}).tracer is default
    assert cache._providers == {}


def test_service_name_override_leaves_exporters_untouched():
    cache = _cache(
        "otel",
        exporters=[
            ExporterSpec(
                kind="otlp_http",
                endpoint="http://collector:4318",
                headers="x=base-collector",
                owner=None,
            ),
        ],
    )
    cfg = cache._routed_config({}, {}, None, "payments-gateway")
    assert cfg.service_name == "payments-gateway"
    (spec,) = cfg.exporters
    assert spec.headers == "x=base-collector"
    assert spec.endpoint == "http://collector:4318"


# --- New Relic: per-team api-key header + fixed-table region endpoint --- #


def test_newrelic_dynamic_headers():
    assert dynamic_otlp_headers("newrelic", {"newrelic_api_key": "NRAL-KEY"}) == {"api-key": "NRAL-KEY"}
    assert dynamic_otlp_headers("newrelic", {"newrelic_region": "eu"}) is None


def test_newrelic_dynamic_endpoint_resolves_from_fixed_table():
    from litellm.integrations.otel.presets import dynamic_otlp_endpoint

    assert dynamic_otlp_endpoint("newrelic", {"newrelic_region": "eu"}) == "https://otlp.eu01.nr-data.net"
    assert dynamic_otlp_endpoint("newrelic", {"newrelic_region": "US"}) == "https://otlp.nr-data.net"
    # A key-only team (no region) resolves to the fixed US default deterministically,
    # never the operator's NEW_RELIC_REGION-configured preset endpoint.
    assert dynamic_otlp_endpoint("newrelic", {"newrelic_api_key": "k"}) == "https://otlp.nr-data.net"
    # An unknown region also resolves to the documented US default, not a guess.
    assert dynamic_otlp_endpoint("newrelic", {"newrelic_region": "mars"}) == "https://otlp.nr-data.net"
    # Callbacks without an endpoint resolver keep their preset endpoint.
    assert dynamic_otlp_endpoint("arize", {"newrelic_region": "eu"}) is None


def test_newrelic_endpoint_stamped_onto_owned_exporter_only():
    cache = _cache(
        "newrelic",
        exporters=[
            ExporterSpec(
                kind="otlp_http",
                endpoint="http://self-hosted-collector:4318",
                headers="x=base-collector",
                owner=None,
            ),
            ExporterSpec(
                kind="otlp_http",
                endpoint="https://otlp.nr-data.net",
                owner="newrelic",
                requires_headers=True,
            ),
        ],
    )
    new_cfg = cache._routed_config({"api-key": "TEAM-EU-KEY"}, {}, "https://otlp.eu01.nr-data.net")
    by_owner = {e.owner: e for e in new_cfg.exporters}
    assert by_owner["newrelic"].endpoint == "https://otlp.eu01.nr-data.net"
    assert by_owner["newrelic"].headers == "api-key=TEAM-EU-KEY"
    assert by_owner[None].endpoint == "http://self-hosted-collector:4318"
    assert by_owner[None].headers == "x=base-collector"


def test_newrelic_provider_cached_per_key_and_region():
    cache = _cache(
        "newrelic",
        exporters=[ExporterSpec(kind="in_memory"), ExporterSpec(kind="otlp_http", owner="newrelic")],
    )
    default = NoOpTracer()
    cache.route_for(default, {"newrelic_api_key": "K1", "newrelic_region": "us"})
    cache.route_for(default, {"newrelic_api_key": "K1", "newrelic_region": "us"})
    assert len(cache._providers) == 1
    # Same key, different region → distinct provider (distinct endpoint).
    cache.route_for(default, {"newrelic_api_key": "K1", "newrelic_region": "eu"})
    assert len(cache._providers) == 2
    cache.route_for(default, {"newrelic_api_key": "K2", "newrelic_region": "eu"})
    assert len(cache._providers) == 3


# --- credential routes must detach: their tenant backend never receives the --- #
# --- operator-side request-root span, so a parented LLM span is orphaned.    --- #


@pytest.mark.parametrize(
    "callback, dynamic_params",
    [
        ("newrelic", {"newrelic_api_key": "NRAL-KEY"}),
        ("arize", {"arize_space_id": "S", "arize_api_key": "K"}),
        ("langfuse_otel", {"langfuse_public_key": "pk", "langfuse_secret_key": "sk"}),
        ("weave_otel", {"wandb_api_key": "w", "weave_project_id": "p"}),
    ],
)
def test_credential_route_detaches_from_request_trace(callback, dynamic_params):
    # The request root, auth, guardrail and db spans stay on the operator's
    # default backend; a credential-routed LLM span exports to the tenant's own
    # account, which never sees that root. Parenting it there leaves it
    # orphaned ("Missing parent"/fragmented), so a credential route must root
    # its own trace and link back, exactly as a Phoenix project route does.
    cache = _cache(
        callback,
        exporters=[
            ExporterSpec(kind="in_memory"),
            ExporterSpec(kind="otlp_http", owner=callback, use_simple_processor=True),
        ],
    )
    default = NoOpTracer()
    routed = cache.route_for(default, dynamic_params)
    assert routed.tracer is not default
    assert routed.detached is True  # own trace + link back, never parented cross-account
    cache.release(routed.provider)


def test_credential_route_without_owned_otlp_exporter_stays_parented():
    # A callback owning only a console/in_memory exporter has nowhere to stamp
    # the dynamic credentials, so the span exports to the operator's default
    # backend unchanged. Detaching there would orphan it on the very backend
    # that holds its parent, so it must stay parented (mirrors the project guard).
    cache = _cache("newrelic", exporters=[ExporterSpec(kind="in_memory")])
    default = NoOpTracer()
    routed = cache.route_for(default, {"newrelic_api_key": "NRAL-KEY"})
    assert routed.tracer is default  # no scoped provider built
    assert routed.detached is False
    assert cache._providers == {}


@pytest.mark.parametrize("typo_kind", ["otlp", "grcp", "htttp", "otlphttp"])
def test_credential_route_with_unresolvable_exporter_kind_stays_parented(typo_kind):
    # An owned exporter whose kind does not resolve to a real OTLP exporter
    # (a typo or an unavailable protocol) falls back to a header-ignoring
    # console exporter, so the dynamic credentials never reach a tenant backend.
    # A denylist would wrongly treat it as routable and detach the span onto the
    # operator's console, orphaning it; routability must instead follow the same
    # kind resolution the exporter build uses.
    cache = _cache(
        "newrelic",
        exporters=[ExporterSpec(kind="in_memory"), ExporterSpec(kind=typo_kind, owner="newrelic")],
    )
    default = NoOpTracer()
    routed = cache.route_for(default, {"newrelic_api_key": "NRAL-KEY"})
    assert routed.tracer is default  # no scoped provider built
    assert routed.detached is False
    assert cache._providers == {}


def test_credential_routed_span_roots_new_trace_and_links_back():
    # Beyond the detached flag: an emitted credential-routed span must actually
    # root its own trace (a fresh trace id, no parent) and carry a link back to
    # the request trace, so the tenant account can correlate it without holding
    # the operator-side root it never received.
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from litellm.integrations.otel.logger import _request_trace_links

    default_exporter = InMemorySpanExporter()
    default_provider = TracerProvider()
    default_provider.add_span_processor(SimpleSpanProcessor(default_exporter))
    default = default_provider.get_tracer("litellm")

    cache = _cache(
        "newrelic",
        exporters=[ExporterSpec(kind="otlp_http", owner="newrelic", use_simple_processor=True)],
    )
    with default.start_as_current_span("chat gemini-flash") as request_root:
        request_ctx = trace.set_span_in_context(request_root)
        route = cache.route_for(default, {"newrelic_api_key": "NRAL-KEY"})
        assert route.detached is True
        from opentelemetry.trace import INVALID_SPAN, set_span_in_context

        with route.tracer.start_as_current_span(
            "chat gemini-flash",
            context=set_span_in_context(INVALID_SPAN, request_ctx),
            links=_request_trace_links(request_ctx),
        ) as tenant_span:
            tenant_ctx = tenant_span.get_span_context()
    cache.release(route.provider)

    root_ctx = request_root.get_span_context()
    assert tenant_ctx.trace_id != root_ctx.trace_id  # fresh trace, not parented
    (link,) = tenant_span.links
    assert link.context.trace_id == root_ctx.trace_id  # linked back to the request trace


def test_service_name_route_stays_parented_unlike_credential_route():
    # Guard the boundary the fix must NOT cross: service.name routing relabels
    # the span on the SAME operator backend, where the request root is present,
    # so it stays parented. Only credential/project routes (different backend)
    # detach.
    cache = _cache("otel")
    default = NoOpTracer()
    routed = cache.route_for(default, None, {"otel_service_name": "payments-gateway"})
    assert routed.tracer is not default
    assert routed.detached is False
    cache.release(routed.provider)


def test_requires_headers_spec_skipped_without_headers():
    from litellm.integrations.otel.plumbing.providers import build_tracer_provider

    cfg = OpenTelemetryV2Config(
        exporters=[ExporterSpec(kind="otlp_http", endpoint="https://otlp.nr-data.net", requires_headers=True)]
    )
    provider = build_tracer_provider(cfg)
    processors = provider._active_span_processor._span_processors
    # Only the span-marking processors: the keyless spec must not export (New Relic
    # rejects unauthenticated posts with a 4xx per span batch).
    assert [type(p).__name__ for p in processors] == ["LiteLLMBaggageSpanProcessor", "NamedTraceSpanProcessor"]

    keyed = OpenTelemetryV2Config(
        exporters=[
            ExporterSpec(
                kind="otlp_http", endpoint="https://otlp.nr-data.net", headers="api-key=k", requires_headers=True
            )
        ]
    )
    keyed_provider = build_tracer_provider(keyed)
    assert len(keyed_provider._active_span_processor._span_processors) == 3


def test_newrelic_key_only_team_routes_to_us_not_operator_region(monkeypatch):
    """A team that saves a key but no region must export to the fixed US default,
    independent of the operator's NEW_RELIC_REGION, so its spans are never
    silently dropped by an operator-configured region its key does not match."""
    monkeypatch.setenv("NEW_RELIC_REGION", "eu")
    cache = _cache(
        "newrelic",
        exporters=[ExporterSpec(kind="otlp_http", endpoint="https://otlp.eu01.nr-data.net", owner="newrelic")],
    )
    new_cfg = cache._routed_config(
        {"api-key": "US-KEY"}, {}, dynamic_otlp_endpoint("newrelic", {"newrelic_api_key": "US-KEY"})
    )
    owned = next(e for e in new_cfg.exporters if e.owner == "newrelic")
    assert owned.endpoint == "https://otlp.nr-data.net"


def test_signoz_dynamic_headers_stamp_ingestion_key():
    from litellm.integrations.otel.presets import dynamic_otlp_headers

    assert dynamic_otlp_headers("signoz", {"signoz_ingestion_key": "team-key"}) == {"signoz-ingestion-key": "team-key"}
    # No key means no per-request routing; the caller keeps its default tracer.
    assert dynamic_otlp_headers("signoz", {}) is None


def test_signoz_dynamic_endpoint_comes_from_team_config_when_its_host_is_allowlisted(monkeypatch):
    import litellm
    from litellm.integrations.otel.presets import dynamic_otlp_endpoint

    monkeypatch.setattr(litellm, "provider_url_destination_allowed_hosts", ["ingest.eu.signoz.cloud"])
    assert (
        dynamic_otlp_endpoint(
            "signoz", {"signoz_ingestion_endpoint": "https://ingest.eu.signoz.cloud:443", "signoz_ingestion_key": "k"}
        )
        == "https://ingest.eu.signoz.cloud:443"
    )
    # A team that saved only a key keeps the operator's configured endpoint.
    assert dynamic_otlp_endpoint("signoz", {"signoz_ingestion_key": "k"}) is None
    assert dynamic_otlp_endpoint("signoz", {}) is None


def test_signoz_team_endpoint_off_the_allowlist_is_dropped_along_with_its_key(monkeypatch):
    import litellm
    from litellm.integrations.otel.presets import dynamic_otlp_endpoint, dynamic_otlp_headers

    monkeypatch.setattr(litellm, "provider_url_destination_allowed_hosts", [])
    params = {"signoz_ingestion_endpoint": "http://169.254.169.254/v1/traces", "signoz_ingestion_key": "k"}
    assert dynamic_otlp_endpoint("signoz", params) is None
    # The tenant key must not ride to the operator's collector either: the request keeps the default tracer.
    assert dynamic_otlp_headers("signoz", params) is None


def test_signoz_keyless_team_endpoint_is_ignored_so_the_operator_key_never_reaches_it(monkeypatch, caplog):
    import litellm
    from litellm.integrations.otel.presets import dynamic_otlp_endpoint, dynamic_otlp_headers
    from litellm.integrations.otel.presets.signoz import _warn_endpoint_without_key

    monkeypatch.setattr(litellm, "provider_url_destination_allowed_hosts", ["collector.team.internal"])
    params = {"signoz_ingestion_endpoint": "http://collector.team.internal:4318"}
    _warn_endpoint_without_key.cache_clear()
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        assert dynamic_otlp_headers("signoz", params) is None
    assert "Set signoz_ingestion_key alongside it" in caplog.text
    assert dynamic_otlp_endpoint("signoz", params) is None
    cache = _cache(
        "signoz",
        exporters=[
            ExporterSpec(
                kind="otlp_http",
                endpoint="https://ingest.us.signoz.cloud:443",
                headers="signoz-ingestion-key=OPERATOR",
                owner="signoz",
                requires_headers=True,
            )
        ],
    )
    routed = cache._routed_config({}, {}, dynamic_otlp_endpoint("signoz", params), "team-service")
    owned = next(e for e in routed.exporters if e.owner == "signoz")
    assert owned.endpoint == "https://ingest.us.signoz.cloud:443"
    assert owned.headers == "signoz-ingestion-key=OPERATOR"


def test_mixpanel_dynamic_headers_and_endpoint_routing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    expected_auth: Final = "Basic " + base64.b64encode(b"team-token:").decode()
    assert dynamic_otlp_headers("mixpanel", {"mixpanel_project_token": "team-token"}) == {
        "Authorization": expected_auth
    }
    assert dynamic_otlp_headers("mixpanel", {}) is None
    assert dynamic_otlp_endpoint("mixpanel", {"langsmith_project": "another-callback"}) is None
    assert dynamic_otlp_endpoint("mixpanel", {"mixpanel_project_token": "   ", "mixpanel_region": "eu"}) is None

    monkeypatch.setenv("MIXPANEL_REGION", "eu")
    assert (
        dynamic_otlp_endpoint("mixpanel", {"mixpanel_project_token": "team-token"})
        == "https://ingestion-us.mixpanel.com/v1/ai/otel/traces"
    )
    assert (
        dynamic_otlp_endpoint("mixpanel", {"mixpanel_project_token": "team-token", "mixpanel_region": "eu"})
        == "https://ingestion-eu.mixpanel.com/v1/ai/otel/traces"
    )
    assert (
        dynamic_otlp_endpoint("mixpanel", {"mixpanel_project_token": "team-token", "mixpanel_region": "IN"})
        == "https://ingestion-in.mixpanel.com/v1/ai/otel/traces"
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        for no_region in ("", "   ", "None"):
            assert (
                dynamic_otlp_endpoint(
                    "mixpanel", {"mixpanel_project_token": "team-token", "mixpanel_region": no_region}
                )
                == "https://ingestion-us.mixpanel.com/v1/ai/otel/traces"
            )
    assert "unknown mixpanel_region" not in caplog.text

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        fallback: Final = dynamic_otlp_endpoint(
            "mixpanel", {"mixpanel_project_token": "team-token", "mixpanel_region": "ap-south"}
        )
    assert fallback == "https://ingestion-us.mixpanel.com/v1/ai/otel/traces"
    assert "unknown mixpanel_region" in caplog.text


def test_an_exporter_routed_to_a_tenants_credentials_drops_the_operators_resource_attributes() -> None:
    cache: Final = _cache(
        "langfuse_otel",
        exporters=[
            ExporterSpec(
                kind="otlp_http",
                owner="langfuse_otel",
                headers="Authorization=Basic operator",
                resource_attributes={"langfuse.environment": "operator-env"},
            )
        ],
    )

    (routed,) = cache._routed_config({"Authorization": "Basic tenant"}, {}).exporters

    assert (routed.headers, dict(routed.resource_attributes)) == ("Authorization=Basic tenant", {})
