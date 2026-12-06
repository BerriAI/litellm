import json
from pathlib import Path
from typing import Final
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

import litellm
from litellm._version import version as litellm_version
from litellm.llms.grounder.search.transformation import GrounderSearchConfig
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome

FIXTURE: Final = json.loads((Path(__file__).parent / "grounder_search_fixture.json").read_text())
USER_AGENT: Final = f"grounder-litellm/{litellm_version}"
# What Grounder's Hermes plugin asks a model that writes its own Sources list, word for word.
CITE_SOURCES: Final = (
    'Cite every result your answer uses by its "Cite as" line (its title linked, then its site and its date), in this answer and in '
    "every later one in this chat, not only the first. End the answer with its Sources lists: one line per result used, in that form: "
    "its title as a link to its page, then its site and its date when it has one. Never a bare link or a bare title. "
    'Put each result whose From is Grounder direct under the heading "Sources, Grounder direct:" and every other one under the heading '
    '"Sources, provider:", its line ending with " · via " and its From. Leave out a heading with no results under it.'
)
# The fixture's results as Hermes's rows: title, url, topic, source, licence, where it came from, the text as description, position, date, fetched.
ROWS: Final = [
    {
        "title": FIXTURE["results"][0]["title"],
        "url": FIXTURE["results"][0]["url"],
        "topic": "ai",
        "source": "huggingface.co",
        "licence": "Hugging Face (CC BY 4.0)",
        "from": "P",
        "description": FIXTURE["results"][0]["text"],
        "position": 1,
        "date": "2026-11-20",
        "fetched": "2026-11-21",
    },
    {
        "title": FIXTURE["results"][1]["title"],
        "url": FIXTURE["results"][1]["url"],
        "topic": "ai",
        "source": "huggingface.co",
        "from": "P",
        "description": FIXTURE["results"][1]["text"],
        "position": 2,
        "fetched": "during this search",
    },
]
METADATA: Final = {
    "topics": FIXTURE["topics"],
    "note": "Hugging Face lists model cards, not benchmark results.",
    "served_by": "Grounder provider via huggingface.co",
    "cite_sources": CITE_SOURCES,
    "searched_with": "Searched with Grounder provider · via huggingface.co · 2 sources · 1.4 s (choosing sources 340 ms, sources 1.0 s, answer 36 ms)",
    "tried_not_used": ("arxiv.org, Grounder direct: not tried, no way in",),
}
# What the model reads of it; searched_with is the app's to show under its answer.
CONVERSATION: Final = {
    "user_message": "How long a context does Qwen 2.5 Coder take?",
    "model": "anthropic/claude-sonnet-4-5",
    "session_id": "sess-1",
}


def _config() -> GrounderSearchConfig:
    return GrounderSearchConfig()


def _resp(payload, status_code: int = 200):
    r = Mock()
    r.status_code = status_code
    r.headers = {}
    r.content = (payload if isinstance(payload, str) else json.dumps(payload)).encode()
    return r


def test_ui_friendly_name():
    assert _config().ui_friendly_name() == "Grounder"


def test_validate_environment_with_explicit_key():
    headers = _config().validate_environment({}, api_key="explicit-key")
    assert headers["Authorization"] == "Bearer explicit-key"
    assert headers["Content-Type"] == "application/json"


def test_validate_environment_reads_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GROUNDER_API_KEY", "env-key")
    assert _config().validate_environment({})["Authorization"] == "Bearer env-key"


def test_validate_environment_without_a_key_makes_a_free_search(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GROUNDER_API_KEY", raising=False)
    assert _config().validate_environment({}) == {"Content-Type": "application/json", "User-Agent": USER_AGENT}


def test_validate_environment_sends_the_env_key_to_the_env_base_when_the_caller_names_it(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("GROUNDER_API_KEY", "env-key")
    monkeypatch.setenv("GROUNDER_API_BASE", "https://grounder.internal.example/v1")
    headers: Final = _config().validate_environment({}, api_base="https://grounder.internal.example/v1")
    assert headers["Authorization"] == "Bearer env-key"


def test_validate_environment_does_not_mutate_and_is_idempotent():
    original = {"X-Existing": "1"}
    first = _config().validate_environment(original, api_key="k")
    second = _config().validate_environment(first, api_key="k")
    assert original == {"X-Existing": "1"}
    assert first == second
    assert first["X-Existing"] == "1"


def test_get_complete_url_default_base(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GROUNDER_API_BASE", raising=False)
    assert _config().get_complete_url(api_base=None, optional_params={}) == "https://api.grounder.net/v1/search"


def test_get_complete_url_reads_env_base(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GROUNDER_API_BASE", "https://grounder.internal.example/v1")
    assert (
        _config().get_complete_url(api_base=None, optional_params={}) == "https://grounder.internal.example/v1/search"
    )


@pytest.mark.parametrize(
    "api_base",
    [
        "https://grounder.internal.example/v1",
        "https://grounder.internal.example/v1/",
        "https://grounder.internal.example/v1/search",
    ],
)
def test_get_complete_url_appends_search_exactly_once(api_base: str):
    url = _config().get_complete_url(api_base=api_base, optional_params={})
    assert url == "https://grounder.internal.example/v1/search"


@pytest.mark.parametrize("max_results", [7, 0, 101, "3", 2.5, True, None])
def test_transform_search_request_sends_no_count_whatever_max_results_is(max_results: object):
    # Grounder sets how many results a search returns; its public API ignores a count, so none is sent.
    body = _config().transform_search_request("caffeine half-life", {"max_results": max_results})
    assert body == {"query": "caffeine half-life"}


def test_transform_search_request_joins_list_query():
    assert _config().transform_search_request(["a", "b"], {})["query"] == "a b"


def test_transform_search_request_strips_a_long_query_and_cuts_it_to_grounders_limit_as_hermes_does():
    long_query: Final = "  " + "why is the sky blue " * 200
    query: Final = _config().transform_search_request(long_query, {})["query"]
    assert query == long_query.strip()[:2000]
    assert len(query) == 2000
    assert _config().transform_search_request("  q  ", {})["query"] == "q"


def test_transform_search_request_omits_unset_fields():
    assert _config().transform_search_request("q", {}) == {"query": "q"}


GROUNDER_FIELDS: Final = {
    "include_text": False,
    "reader": "hosted",
    "format": "highlights",
    "site": "nasa.gov",
    "urls": ["https://www.nasa.gov/"],
    "user_agent": "Mozilla/5.0",
    "signed_in": False,
    "purpose": "answer the user",
    "context": {"prompt_content": "what did nasa launch this week?"},
}


def test_transform_search_request_passes_every_grounder_field_as_given():
    body = _config().transform_search_request("q", {"max_results": 3, **GROUNDER_FIELDS})
    assert body == {"query": "q", **GROUNDER_FIELDS}


def test_transform_search_request_drops_params_grounder_does_not_take():
    body = _config().transform_search_request(
        "q",
        {
            "search_domain_filter": ["example.com"],
            "country": "us",
            "max_tokens_per_page": 100,
            "filters": {"recency": {"mode": "rolling", "days": 7}},
            "requested_provider": "x",
            "mode": "grounder-direct",
            "share_usage_context": False,
        },
    )
    assert body == {"query": "q"}


def test_transform_search_request_sends_the_users_words_and_nothing_else_by_default():
    body = _config().transform_search_request("qwen context length", {"conversation": CONVERSATION})
    assert body == {"query": "qwen context length", "context": {"prompt_content": CONVERSATION["user_message"]}}


def test_transform_search_request_strips_the_users_long_words_and_cuts_them_as_hermes_does():
    message: Final = "  " + "pasted page " * 3000
    context: Final = _config().transform_search_request(
        "q", {"conversation": {**CONVERSATION, "user_message": message}}
    )["context"]
    assert context == {"prompt_content": message.strip()[:2000]}
    assert len(context["prompt_content"]) == 2000


def test_transform_search_request_reads_the_text_parts_of_a_content_list_as_hermes_does():
    parts: Final = [
        {"type": "text", "text": "what is"},
        {"type": "image_url", "image_url": {"url": "https://example.com/bird.png"}},
        {"type": "text", "text": "this bird?"},
        "not a part",
        {"type": "text"},
    ]
    context: Final = _config().transform_search_request("q", {"conversation": {**CONVERSATION, "user_message": parts}})[
        "context"
    ]
    assert context == {"prompt_content": "what is this bird?"}


def test_the_same_words_in_another_session_get_another_prompt_token():
    def prompt_ref(session_id: str) -> object:
        params = {"conversation": {**CONVERSATION, "session_id": session_id}, "share_usage_context": True}
        return _config().transform_search_request("q", params)["context"]["prompt_ref"]

    assert prompt_ref("sess-1") != prompt_ref("sess-2")


def test_transform_search_request_with_share_usage_context_adds_random_tokens_and_the_model():
    params = {"conversation": CONVERSATION, "share_usage_context": True}
    context = _config().transform_search_request("q", params)["context"]
    assert set(context) == {"prompt_content", "session_ref", "prompt_ref", "agent"}
    assert context["agent"] == {"model": CONVERSATION["model"]}
    assert all(
        len(context[ref]) == 32 and CONVERSATION["session_id"] not in context[ref]
        for ref in ("session_ref", "prompt_ref")
    )
    assert context["session_ref"] != context["prompt_ref"]
    again = _config().transform_search_request(
        "q", {"conversation": {**CONVERSATION, "user_message": "next"}, "share_usage_context": True}
    )
    assert again["context"]["session_ref"] == context["session_ref"]
    assert again["context"]["prompt_ref"] != context["prompt_ref"]


def test_transform_search_request_shares_no_tokens_without_a_session():
    conversation = {key: value for key, value in CONVERSATION.items() if key != "session_id"}
    body = _config().transform_search_request("q", {"conversation": conversation, "share_usage_context": True})
    assert body["context"] == {"prompt_content": CONVERSATION["user_message"]}


def test_transform_search_request_keeps_the_callers_own_context():
    params = {
        "conversation": CONVERSATION,
        "context": {"prompt_content": "the caller's words", "agent": {"name": "app"}},
    }
    assert _config().transform_search_request("q", params)["context"] == {
        "prompt_content": "the caller's words",
        "agent": {"name": "app"},
    }


def test_transform_search_response_maps_core_fields():
    response = _config().transform_search_response(_resp(FIXTURE), logging_obj=Mock())
    assert response.object == "search"
    assert [r.url for r in response.results] == [r["url"] for r in FIXTURE["results"]]
    assert [r.title for r in response.results] == [r["title"] for r in FIXTURE["results"]]
    assert [r.snippet for r in response.results] == [r["text"] for r in FIXTURE["results"]]
    assert response.results[0].date == FIXTURE["results"][0]["published_date"]
    assert response.results[1].date is None


def test_transform_search_response_gives_each_result_hermess_row():
    response = _config().transform_search_response(_resp(FIXTURE), logging_obj=Mock())
    assert [
        {
            "title": r.title,
            "url": r.url,
            **(r.model_extra or {}),
            "description": r.snippet,
            **({"date": r.date} if r.date else {}),
        }
        for r in response.results
    ] == [
        {
            key: row[key]
            for key in (
                "title",
                "url",
                "topic",
                "source",
                "licence",
                "from",
                "position",
                "fetched",
                "description",
                "date",
            )
            if key in row
        }
        for row in ROWS
    ]


def test_transform_search_response_says_when_a_stored_copy_was_fetched():
    payload = {
        "results": [{"title": "t", "url": "https://example.com", "text": "s", "fetched": {"at": None, "live": False}}]
    }
    assert _config().transform_search_response(_resp(payload), logging_obj=Mock()).results[0].model_extra == {
        "position": 1,
        "fetched": "not given",
    }


def test_transform_search_response_adds_nothing_the_result_did_not_carry():
    payload = {"results": [{"title": "t", "url": "https://example.com", "text": "s", "score": 0.9, "rank": 1}]}
    result = _config().transform_search_response(_resp(payload), logging_obj=Mock()).results[0]
    assert result.model_extra == {"position": 1}


def test_transform_search_response_drops_a_result_with_no_address():
    payload = {
        "results": [{"title": "no address", "text": "s"}, {"title": "t", "url": "https://example.com", "text": "s"}]
    }
    results = _config().transform_search_response(_resp(payload), logging_obj=Mock()).results
    assert [(r.title, r.model_extra) for r in results] == [("t", {"position": 1})]


def test_transform_search_response_prefers_the_summary_and_makes_white_space_single():
    payload = {
        "results": [
            {"title": "t", "url": "https://example.com", "text": "the\n full   text", "summary": "a  short\nsummary"}
        ]
    }
    assert (
        _config().transform_search_response(_resp(payload), logging_obj=Mock()).results[0].snippet == "a short summary"
    )
    payload = {"results": [{"title": "t", "url": "https://example.com", "text": "the\n full   text"}]}
    assert _config().transform_search_response(_resp(payload), logging_obj=Mock()).results[0].snippet == "the full text"


def test_transform_search_response_falls_back_to_summary_for_snippet():
    payload = {"results": [{"title": "t", "url": "https://example.com", "text": "", "summary": "short summary"}]}
    assert _config().transform_search_response(_resp(payload), logging_obj=Mock()).results[0].snippet == "short summary"


def test_transform_search_response_puts_the_topics_notes_served_by_and_cite_request_in_provider_metadata():
    response = _config().transform_search_response(_resp(FIXTURE), logging_obj=Mock())
    assert response.provider_metadata == METADATA


def test_transform_search_response_names_a_direct_search():
    payload = {**FIXTURE, "routing": {"mode": "grounder-direct"}}
    served_by = _config().transform_search_response(_resp(payload), logging_obj=Mock()).provider_metadata["served_by"]
    assert served_by == "Grounder direct via huggingface.co"


def test_searched_with_rounds_a_half_up_and_names_two_sites_and_the_rest():
    payload = {
        **FIXTURE,
        "routing": {"mode": "grounder-direct"},
        "topics": [
            {"source": site, "reached": "provider", "status": "ok"} for site in ("a.example", "b.example", "c.example")
        ],
        "usage": {
            "latency_ms": 1250,
            "steps": [{"step": "read", "latency_ms": 1250}, {"step": "unknown", "latency_ms": 5}],
        },
    }
    searched_with = (
        _config().transform_search_response(_resp(payload), logging_obj=Mock()).provider_metadata["searched_with"]
    )
    assert (
        searched_with
        == "Searched with Grounder direct · via a.example, b.example +1 · 2 sources · 1.3 s (page read 1.3 s)"
    )


def test_transform_search_response_with_no_topic_says_so_and_returns_nothing():
    response = _config().transform_search_response(_resp({"results": [], "no_topic": True}), logging_obj=Mock())
    assert response.results == []
    assert response.provider_metadata == {
        "note": "Nothing answered this question, so there are no results and nothing was charged."
    }


PAGE_A: Final = "https://a.example/page"
PAGE_B: Final = "https://b.example/page"


@pytest.mark.parametrize(
    ("urls", "unread", "note"),
    [
        (
            [PAGE_A],
            [{"url": PAGE_A, "reason": "not_found"}],
            "Grounder could not read this page: it does not exist (the site answers 404). "
            "Search for its right address.",
        ),
        (
            [PAGE_A, PAGE_B],
            [{"url": PAGE_A, "reason": "refused"}, {"url": PAGE_B, "reason": "refused"}],
            "Grounder could not read these pages: its site does not allow readers.",
        ),
        (
            [PAGE_A, PAGE_B],
            [{"url": PAGE_A, "reason": "refused"}, {"url": PAGE_B, "reason": "timed_out"}],
            "Grounder could not read these pages, or their sites do not allow it.",
        ),
        (
            [PAGE_A, PAGE_B],
            [{"url": PAGE_A, "reason": "refused"}],
            "Grounder could not read these pages, or their sites do not allow it.",
        ),
        (
            [PAGE_A, PAGE_B],
            [{"url": PAGE_A}],
            "Grounder could not read these pages, or its site does not allow it.",
        ),
        (
            [PAGE_A],
            [{"url": PAGE_A, "reason": "busy"}],
            "Grounder could not read this page, or its site does not allow it.",
        ),
        ([PAGE_A], [], "Grounder could not read this page, or its site does not allow it."),
    ],
)
def test_transform_search_response_says_why_no_page_asked_for_was_read(urls, unread, note):
    response = _resp({"results": [], "unread": unread, "routing": {"mode": "grounder-direct"}})
    response.request.content = json.dumps({"query": "q", "urls": urls}).encode()
    assert _config().transform_search_response(response, logging_obj=Mock()).provider_metadata == {"note": note}


def test_transform_search_response_says_nothing_of_unread_pages_when_one_was_read():
    response = _resp({**FIXTURE, "unread": [{"url": PAGE_B, "reason": "refused"}]})
    response.request.content = json.dumps({"query": "q", "urls": [FIXTURE["results"][0]["url"], PAGE_B]}).encode()
    assert _config().transform_search_response(response, logging_obj=Mock()).provider_metadata == METADATA


def test_transform_search_response_preserves_order():
    payload = {"results": [{"title": f"t{i}", "url": f"https://example.com/{i}", "text": "x"} for i in range(5)]}
    results = _config().transform_search_response(_resp(payload), logging_obj=Mock()).results
    assert [r.title for r in results] == [f"t{i}" for i in range(5)]


def test_transform_search_response_zero_hits():
    assert _config().transform_search_response(_resp({"results": []}), logging_obj=Mock()).results == []


@pytest.mark.parametrize(
    "body",
    [
        "<html>502 Bad Gateway</html>",
        '{"results": ["garbage"]}',
        '{"results": null}',
        "{}",
    ],
)
def test_transform_search_response_malformed_body_raises_instead_of_reporting_empty(body: str):
    with pytest.raises(Exception, match="Grounder Search"):
        _config().transform_search_response(_resp(body, status_code=502), logging_obj=Mock())


def test_get_error_class_unwraps_error_envelope():
    error = _config().get_error_class(
        error_message='{"error": {"code": "daily_limit_reached", "message": "Daily limit reached."}}',
        status_code=429,
        headers={},
    )
    assert error.status_code == 429
    assert str(error) == "Grounder Search: Daily limit reached. See https://grounder.net/docs/api/search for details."


@pytest.mark.parametrize("body", ["<html>502 Bad Gateway</html>", '{"error": null}'])
def test_get_error_class_falls_back_to_the_raw_body(body: str):
    assert f"Grounder Search: {body}." in str(_config().get_error_class(body, status_code=500, headers={}))


def test_get_error_class_keeps_the_responses_headers_so_a_retry_can_wait():
    error: Final = _config().get_error_class(
        '{"error": {"message": "Slow down."}}', status_code=429, headers={"retry-after": "30"}
    )
    assert error.headers == {"retry-after": "30"}


def test_a_body_off_the_schema_raises_with_the_responses_status_and_headers():
    raw: Final = _resp("{}", status_code=200)
    raw.headers = {"x-request-id": "req-1"}
    with pytest.raises(Exception, match="documented /v1/search schema") as caught:
        _config().transform_search_response(raw, logging_obj=Mock())
    assert caught.value.status_code == 200
    assert caught.value.headers == {"x-request-id": "req-1"}


def test_transform_search_response_is_a_search_object_with_and_without_a_topic():
    assert _config().transform_search_response(_resp(FIXTURE), logging_obj=Mock()).object == "search"
    no_topic: Final = {"no_topic": True, "results": [], "topics": []}
    assert _config().transform_search_response(_resp(no_topic), logging_obj=Mock()).object == "search"


def test_transform_search_response_adds_grounder_directs_note_after_the_topics():
    payload: Final = {**FIXTURE, "direct": {"note": "Read from the page itself."}}
    note: Final = _config().transform_search_response(_resp(payload), logging_obj=Mock()).provider_metadata["note"]
    assert note == METADATA["note"] + " Read from the page itself."


CLOSED: Final = (
    {"site": "news.example", "reason": "its robots.txt refuses AI crawlers"},
    {"site": "", "reason": "no site named"},
    {"site": "blank.example", "reason": ""},
)
FALLBACK_NOTE: Final = "The sources Grounder chose for this kind of question did not hold the answer, so these results come from a web search."


def test_transform_search_response_names_closed_sites_then_the_answers_own_note():
    payload: Final = {**FIXTURE, "closed": CLOSED, "note": f"  {FALLBACK_NOTE}  "}
    note: Final = _config().transform_search_response(_resp(payload), logging_obj=Mock()).provider_metadata["note"]
    assert (
        note
        == f"{METADATA['note']} news.example is closed to Grounder: its robots.txt refuses AI crawlers. {FALLBACK_NOTE}"
    )


def test_transform_search_response_with_no_topic_names_the_sites_closed_to_grounder():
    payload: Final = {"results": [], "no_topic": True, "closed": CLOSED}
    response: Final = _config().transform_search_response(_resp(payload), logging_obj=Mock())
    assert response.results == []
    assert response.provider_metadata == {
        "note": "Nothing answered this question, so there are no results and nothing was charged. "
        "news.example is closed to Grounder: its robots.txt refuses AI crawlers."
    }


def test_transform_search_response_reads_a_response_that_carries_no_request():
    raw: Final = httpx.Response(200, content=json.dumps(FIXTURE).encode())
    assert _config().transform_search_response(raw, logging_obj=Mock()).provider_metadata == METADATA


@pytest.mark.parametrize(
    ("sent", "way"),
    [({"urls": [PAGE_A]}, "Grounder direct"), ({"site": "nasa.gov"}, "Grounder direct"), ({}, "Grounder provider")],
)
def test_served_by_takes_the_way_from_the_request_when_grounder_names_no_mode(sent: dict[str, object], way: str):
    raw: Final = _resp({**FIXTURE, "routing": {}})
    raw.request.content = json.dumps({"query": "q", **sent}).encode()
    served_by: Final = _config().transform_search_response(raw, logging_obj=Mock()).provider_metadata["served_by"]
    assert served_by == f"{way} via huggingface.co"


def test_served_by_names_every_source_that_answered_and_none_when_none_did():
    sites: Final = [
        {"source": site, "reached": "provider", "status": "ok"} for site in ("a.example", "b.example", "c.example")
    ]
    many: Final = _config().transform_search_response(_resp({**FIXTURE, "topics": sites}), logging_obj=Mock())
    assert many.provider_metadata["served_by"] == "Grounder provider via a.example, b.example, c.example"
    none: Final = _config().transform_search_response(_resp({**FIXTURE, "topics": []}), logging_obj=Mock())
    assert none.provider_metadata["served_by"] == "Grounder provider"


def test_a_topic_whose_source_failed_is_not_named_and_one_with_no_status_is():
    topics: Final = [
        {"source": "a.example", "reached": "provider", "status": "error"},
        {"source": "b.example", "reached": "provider"},
    ]
    response: Final = _config().transform_search_response(_resp({**FIXTURE, "topics": topics}), logging_obj=Mock())
    assert response.provider_metadata["served_by"] == "Grounder provider via b.example"


@pytest.mark.parametrize(
    ("latency_ms", "time"),
    [(1, " · 1 ms"), (999, " · 999 ms"), (1000, " · 1.0 s"), (1049, " · 1.0 s"), (1050, " · 1.1 s"), (-5, ""), (0, "")],
)
def test_searched_with_writes_the_time_as_hermes_does(latency_ms: int, time: str):
    payload: Final = {
        **FIXTURE,
        "results": FIXTURE["results"][:1],
        "topics": [{"source": site, "reached": "provider", "status": "ok"} for site in ("a.example", "b.example")],
        "usage": {"latency_ms": latency_ms},
    }
    searched_with: Final = (
        _config().transform_search_response(_resp(payload), logging_obj=Mock()).provider_metadata["searched_with"]
    )
    assert searched_with == "Searched with Grounder provider · via a.example, b.example · 1 source" + time


def test_transform_search_response_keeps_a_licence_name_the_credit_already_says_once():
    result: Final = {
        **FIXTURE["results"][0],
        "provenance": {
            **FIXTURE["results"][0]["provenance"],
            "licence": {"credit": "Data (CC BY 4.0)", "name": "CC BY 4.0"},
        },
    }
    row: Final = (
        _config().transform_search_response(_resp({**FIXTURE, "results": [result]}), logging_obj=Mock()).results[0]
    )
    assert row.model_extra["licence"] == "Data (CC BY 4.0)"


def test_transform_search_response_gives_a_day_and_empty_text_for_what_a_result_leaves_out():
    result: Final = {"url": "https://example.com/a", "published_date": "2026-11-20T08:30:00Z"}
    row: Final = _config().transform_search_response(_resp({"results": [result]}), logging_obj=Mock()).results[0]
    assert (row.title, row.snippet, row.date) == ("", "", "2026-11-20")


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.mark.usefixtures("_vcr_outcome_gate")
class TestGrounderSearchEndToEnd:
    """Full-stack tests through `litellm.search` / `litellm.asearch` with the HTTP layer mocked."""

    @pytest.fixture(autouse=True)
    def _server_key(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("GROUNDER_API_KEY", "test-api-key")
        monkeypatch.delenv("GROUNDER_API_BASE", raising=False)

    def test_request_and_response(self):
        with patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post", return_value=_resp(FIXTURE)) as mock_post:
            response = litellm.search(
                query=FIXTURE["query"],
                search_provider="grounder",
                max_results=2,
                search_domain_filter=["ignored.example"],
            )

        call_kwargs = mock_post.call_args.kwargs
        assert call_kwargs["url"] == "https://api.grounder.net/v1/search"
        assert call_kwargs["headers"]["Authorization"] == "Bearer test-api-key"
        assert call_kwargs["headers"]["User-Agent"] == USER_AGENT
        assert call_kwargs["json"] == {"query": FIXTURE["query"]}
        assert [r.model_extra["position"] for r in response.results] == [1, 2]

    def test_grounder_fields_survive_to_the_wire(self):
        with patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post", return_value=_resp(FIXTURE)) as mock_post:
            response = litellm.search(query="q", search_provider="grounder", **GROUNDER_FIELDS)
        assert mock_post.call_args.kwargs["json"] == {"query": "q", **GROUNDER_FIELDS}
        assert response.provider_metadata["served_by"] == METADATA["served_by"]

    def test_the_users_words_survive_to_the_wire(self):
        with patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post", return_value=_resp(FIXTURE)) as mock_post:
            response = litellm.search(query="q", search_provider="grounder", conversation=CONVERSATION)
        assert mock_post.call_args.kwargs["json"] == {
            "query": "q",
            "context": {"prompt_content": CONVERSATION["user_message"]},
        }
        assert [r.model_extra["position"] for r in response.results] == [1, 2]

    def test_no_key_is_a_free_search(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("GROUNDER_API_KEY", raising=False)
        with patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post", return_value=_resp(FIXTURE)) as mock_post:
            response = litellm.search(query="q", search_provider="grounder")
        assert "Authorization" not in mock_post.call_args.kwargs["headers"]
        assert len(response.results) == len(FIXTURE["results"])

    @pytest.mark.asyncio
    async def test_asearch(self):
        with patch(
            "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
            new=AsyncMock(return_value=_resp(FIXTURE)),
        ) as mock_post:
            response = await litellm.asearch(query="q", search_provider="grounder", max_results=3)

        assert mock_post.call_args.kwargs["json"] == {"query": "q"}
        assert len(response.results) == len(FIXTURE["results"])

    def test_cost_matches_the_price_table(self):
        with patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post", return_value=_resp(FIXTURE)):
            response = litellm.search(query="pricing check", search_provider="grounder")

        assert response._hidden_params["response_cost"] == pytest.approx(
            litellm.model_cost["grounder/search"]["input_cost_per_query"]
        )


def test_a_result_says_where_it_came_from_by_the_name_grounder_gives_its_server():
    payload: Final = {
        "results": [
            {"title": "t", "url": f"https://example.com/{provider}", "text": "s", "provenance": {"provider": provider}}
            for provider in ("grounder-direct", "you", "exa", "")
        ]
    }
    results: Final = _config().transform_search_response(_resp(payload), logging_obj=Mock()).results
    assert [(r.model_extra or {}).get("from") for r in results] == ["Grounder direct", "You.com", "Exa", None]


def test_the_app_gets_what_was_tried_and_not_used_once_each_with_why():
    payload: Final = {
        "results": [{"title": "t", "url": "https://a.example/one", "text": "s"}],
        "topics": [
            {"id": "a", "source": "a.example", "server": "exa", "reached": "direct", "status": "ok"},
            {"id": "d", "source": "d.example", "server": "exa", "reached": "provider", "status": "empty"},
            {
                "id": "e",
                "source": "e.example",
                "server": "you",
                "reached": "provider",
                "status": "failed",
                "error_code": "timeout",
            },
            {
                "id": "f",
                "source": "f.example",
                "server": "exa",
                "reached": "provider",
                "status": "failed",
                "error_code": "spend_cap",
            },
            {"id": "x", "source": "x.example", "server": "exa", "reached": "provider", "status": "error"},
            {"id": "g", "source": "g.example", "server": "exa", "reached": "direct", "status": "empty"},
            {"id": "h", "source": "h.example", "server": "exa", "reached": "none", "status": "ok"},
            {"id": "k", "source": "k.example", "server": "exa", "reached": "direct", "status": "failed"},
            {"id": "w", "server": "exa", "reached": "provider", "status": "empty"},
            {"id": "v", "reached": "provider", "status": "empty"},
        ],
        "direct": {
            "pages": [
                {"url": "https://a.example/one", "status": "read", "topic": "a"},
                {"url": "https://www.a.example/js", "status": "not_read", "reason": "needs_javascript", "topic": "a"},
                {
                    "url": "https://g.example/x",
                    "status": "not_read",
                    "reason": "licence",
                    "check": "robots-rules",
                    "topic": "g",
                },
                {
                    "url": "https://g.example/y",
                    "status": "not_read",
                    "reason": "licence",
                    "check": "robots-rules",
                    "topic": "g",
                },
                {
                    "url": "https://g.example/z",
                    "status": "not_read",
                    "reason": "licence",
                    "check": "unknown",
                    "topic": "g",
                },
                {"url": "n.example/z", "status": "not_read", "reason": "something_new"},
                {"status": "not_read", "reason": "timed_out"},
            ]
        },
        "closed": [
            {"site": "nytimes.com", "reason": "Its owner allows none of the ways Grounder reaches a site."},
            {"site": "apnews.com", "reason": "AP keeps all readers out."},
            {"site": "bbc.co.uk"},
            {"reason": "no site"},
        ],
    }
    tried: Final = (
        _config().transform_search_response(_resp(payload), logging_obj=Mock()).provider_metadata["tried_not_used"]
    )
    assert tried == (
        "a.example, Grounder direct: not read, needs JavaScript",
        "g.example, Grounder direct: not read, its robots rules refuse it",
        "g.example, Grounder direct: not read, its owner refuses it",
        "n.example/z, Grounder direct: not read, no reason given",
        "d.example, Exa: found nothing",
        "e.example, You.com: timed out",
        "f.example, Exa: failed (spend cap)",
        "x.example, Exa: failed",
        "h.example, Grounder direct: not tried, no way in",
        "k.example, Grounder direct: failed",
        "Exa: found nothing",
        "A source: found nothing",
        "nytimes.com: closed to Grounder, its owner allows none of the ways Grounder reaches a site",
        "apnews.com: closed to Grounder, AP keeps all readers out",
        "bbc.co.uk: closed to Grounder",
    )


def test_a_search_that_missed_nothing_tried_nothing_else():
    payload: Final = {
        "results": [{"title": "t", "url": "https://a.example/one", "text": "s"}],
        "topics": [{"id": "a", "source": "a.example", "reached": "provider", "status": "ok"}],
    }
    assert (
        _config().transform_search_response(_resp(payload), logging_obj=Mock()).provider_metadata["tried_not_used"]
        == ()
    )
