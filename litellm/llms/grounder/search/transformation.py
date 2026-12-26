"""
Calls Grounder's /v1/search endpoint to search the web.

Grounder API Reference: https://grounder.net/docs/api/search
"""

from __future__ import annotations

import hashlib
import re
import secrets
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit

import httpx
from pydantic import ConfigDict, TypeAdapter, ValidationError

from litellm._version import version as _litellm_version
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.search.transformation import (
    BaseSearchConfig,
    SearchResponse,
    SearchResult,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.base import LiteLLMBaseModel

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

_GROUNDER_DOCS_URL: Final = "https://grounder.net/docs/api/search"


# Grounder's own /v1/search request fields (its OpenAPI `SearchRequest`) besides `query`. A caller passes any of them to
# `litellm.search()` as a provider-specific param and it goes to Grounder as given; `query` comes from LiteLLM's own param.
_GROUNDER_FIELDS: Final = (
    "include_text",
    "reader",
    "format",
    "site",
    "urls",
    "user_agent",
    "signed_in",
    "purpose",
    "context",
)

# Grounder names a search sent with this user agent LiteLLM, with LiteLLM's version, as it names its Hermes plugin's searches Hermes Agent.
_USER_AGENT: Final = f"grounder-litellm/{_litellm_version}"

# What Grounder's Hermes plugin hands its model with a search, word for word, so the two harnesses give the same data: a model that
# writes its own Sources list (LiteLLM adds none under an answer) is asked to cite this way, and a question no source fits says so.
_CITE_SOURCES: Final = (
    'Cite every result your answer uses by its "Cite as" line (its title linked, then its site and its date), in this answer and in '
    "every later one in this chat, not only the first. End the answer with its Sources lists: one line per result used, in that form: "
    "its title as a link to its page, then its site and its date when it has one. Never a bare link or a bare title. "
    'Put each result whose From is Grounder direct under the heading "Sources, Grounder direct:" and every other one under the heading '
    '"Sources, provider:", its line ending with " · via " and its From. Leave out a heading with no results under it.'
)
_NO_TOPIC_NOTE: Final = "Nothing answered this question, so there are no results and nothing was charged."
# Why a page was not read, by the reason Grounder gives in `unread`, in the Hermes plugin's words.
_UNREAD_NOTES: Final = MappingProxyType(
    {
        "not_found": (
            "Grounder could not read this page: it does not exist (the site answers 404). Search for its right address."
        ),
        "refused": "Grounder could not read this page: its site does not allow readers.",
        "timed_out": "Grounder could not read this page in time: the site was too slow. Try again.",
    }
)
_NOT_READ_NOTE: Final = "Grounder could not read this page, or its site does not allow it."
_NOT_READ_MIXED_NOTE: Final = "Grounder could not read these pages, or their sites do not allow it."
_DIRECT_MODE: Final = "grounder-direct"
_GROUNDER_DIRECT: Final = "Grounder direct"
# The names Grounder gives the servers that return results, as the Hermes plugin's PROVIDER_NAMES; any other is its id capitalized.
_PROVIDER_NAMES: Final = MappingProxyType(
    {
        "you": "You.com",
        "xai": "xAI",
        "newsapi": "NewsAPI.ai",
        "tinyfish": "TinyFish",
        "aeroapi": "FlightAware",
        "ap-elections": "AP Elections",
        "bestbuy": "Best Buy",
        "espn": "ESPN",
        "fed": "Federal Reserve",
        "mlb": "MLB",
        "nws": "National Weather Service",
        "odds-api": "The Odds API",
        "openf1": "OpenF1",
        "queue-times": "Queue-Times.com",
        "seatgeek": "SeatGeek",
        "statuspage": "Status pages",
        "truth-social": "Truth Social",
        "usgs": "USGS",
        "yahoo-finance": "Yahoo Finance",
        "youtube": "YouTube",
    }
)
# Why a page Grounder direct picked was not read, and which check refused it, in the Hermes plugin's words.
_PAGE_WHY: Final = MappingProxyType(
    {
        "licence": "its owner refuses it",
        "site_check": "its site could not be checked",
        "not_found": "page not found",
        "site_error": "its site answered with an error",
        "timed_out": "timed out",
        "too_large": "too large to read",
        "not_text": "not a text page",
        "needs_javascript": "needs JavaScript",
        "unreadable": "could not be read",
        "address_refused": "its address is not allowed",
        "too_many_redirects": "too many redirects",
        "busy": "the reader was busy",
    }
)
_CHECK_WORDS: Final = MappingProxyType(
    {
        "robots-rules": "its robots rules refuse it",
        "content-signal": "its content signals refuse it",
        "content-usage": "its content usage rules refuse it",
        "robots-refused": "its robots.txt refused the reader",
        "rsl-license": "its RSL licence refuses it",
        "tdmrep": "its TDMRep refuses it",
        "page-optout": "the page opts out",
    }
)
_SCHEME: Final = re.compile(r"[a-z][a-z0-9+.-]*://", re.I)
_CAPITAL_WORD: Final = re.compile(r"^([A-Z])(?=[a-z])")
_ANSWERED_MODES: Final = frozenset({"grounder-provider", _DIRECT_MODE})
_MODEL_MAX_CHARS: Final = 80
# Grounder's limit on a query and on the user's words a search carries. The Hermes plugin cuts both to it, so a long question or a
# pasted page still searches, and Grounder records the same words from either harness.
_MAX_QUERY_CHARS: Final = 2000
# What each of `usage.steps` is called on the "Searched with" line, as the Hermes plugin writes it under an answer.
_STEP_WORDS: Final = MappingProxyType(
    {
        "choose": "choosing sources",
        "sources": "sources",
        "licence": "licence check",
        "pages": "page pick",
        "read": "page read",
        "answer": "answer",
    }
)

# Makes the session and prompt tokens random to everyone: they cannot be worked back to a LiteLLM id, and last only as long as this process.
_SALT: Final = secrets.token_bytes(16)
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_JSON_ARRAY: Final = TypeAdapter(tuple[object, ...])


class _GrounderResult(LiteLLMBaseModel):
    """One result, with the fields a result row carries; the rest of what Grounder returns for it stays in Grounder's records."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    title: str | None = None
    url: str | None = None
    text: str | None = None
    summary: str | None = None
    published_date: str | None = None
    provenance: Mapping[str, object] | None = None
    fetched: Mapping[str, object] | None = None


class _GrounderSearchResponse(LiteLLMBaseModel):
    """Grounder's /v1/search response envelope, with the fields the rows, notes and served_by line are made from."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    # Required: a search with no hits returns `[]`, so an absent `results` means the body is
    # not a search response and must not be reported as a successful empty search.
    results: tuple[_GrounderResult, ...]
    topics: tuple[Mapping[str, object], ...] = ()
    routing: Mapping[str, object] | None = None
    direct: Mapping[str, object] | None = None
    usage: Mapping[str, object] | None = None
    no_topic: bool | None = None
    unread: tuple[Mapping[str, object], ...] = ()
    closed: tuple[Mapping[str, object], ...] = ()
    note: str | None = None


def _closed_words(parsed: _GrounderSearchResponse) -> tuple[str, ...]:
    """Each site the question named that its owner keeps Grounder from, with why, and the answer's note, in the Hermes plugin's words."""
    closed: Final = tuple(
        f"{entry['site']} is closed to Grounder: {entry['reason']}."
        for entry in parsed.closed
        if entry.get("site") and entry.get("reason")
    )
    note: Final = (parsed.note or "").strip()
    return (*closed, note) if note else closed


class _ErrorEnvelope(LiteLLMBaseModel):
    """Grounder reports errors as `{"error": {"code": ..., "message": ...}}`."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    class _Error(LiteLLMBaseModel):
        model_config = ConfigDict(extra="ignore", frozen=True)

        code: str | None = None
        message: str | None = None

    error: _Error | None = None


def _present(fields: Mapping[str, object]) -> Mapping[str, object]:
    """The entries of `fields` whose value is set, to spread into a payload."""
    return MappingProxyType({key: value for key, value in fields.items() if value is not None})


class GrounderSearchConfig(BaseSearchConfig):
    GROUNDER_API_BASE = "https://api.grounder.net/v1"

    @staticmethod
    def ui_friendly_name() -> str:
        return "Grounder"

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: BaseSearchConfig.validate_environment signature
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig.validate_environment signature
    ) -> dict[str, object]:  # mutable-ok: the http handler passes this straight to httpx as headers
        """
        Validate environment and return headers.

        Returns a new dict rather than mutating ``headers``: the http handler calls this
        a second time after ``litellm/search/main.py`` already did, so it has to be idempotent.
        """
        resolved_api_key: Final = self.resolve_server_api_key(
            caller_api_key=api_key,
            caller_api_base=api_base,
            key_env_vars=("GROUNDER_API_KEY",),
            base_env_var="GROUNDER_API_BASE",
            default_api_base=self.GROUNDER_API_BASE,
        )
        # With no key the search is one of Grounder's free searches, which need no account; a key lifts the limit.
        return {
            **headers,
            **({"Authorization": f"Bearer {resolved_api_key}"} if resolved_api_key else {}),
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
        }

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: dict[str, object],  # mutable-ok: BaseSearchConfig.get_complete_url signature
        data: dict[str, object] | list[dict[str, object]] | None = None,  # mutable-ok: base signature
        **kwargs: object,  # kwargs-ok: BaseSearchConfig.get_complete_url signature
    ) -> str:
        return ensure_api_route(api_base or get_secret_str("GROUNDER_API_BASE") or self.GROUNDER_API_BASE, "search")

    def transform_search_request(
        self,
        query: str | list[str],  # mutable-ok: BaseSearchConfig.transform_search_request signature
        optional_params: dict[str, object],  # mutable-ok: base signature
        **kwargs: object,  # kwargs-ok: BaseSearchConfig.transform_search_request signature
    ) -> dict[str, object]:  # mutable-ok: the http handler passes this straight to httpx as the JSON body
        """
        Transform Search request to Grounder API format.

        - query -> query (a list is joined with spaces; Grounder takes a single string), stripped and cut to Grounder's
          2,000-character limit, as the Hermes plugin cuts it
        - Grounder's own request fields, passed to `litellm.search()` as provider-specific params, as given:
          include_text, reader, format, site, urls, user_agent, signed_in, purpose and context (e.g.
          `{"prompt_content": "<the user's message>"}`)

        `max_results`, `search_domain_filter`, `country`, `max_tokens_per_page` and `filters` have no Grounder field and are dropped;
        Grounder sets how many results a search returns, as it does for its Hermes plugin. Pass `site` for one site.

        What the search was for goes in `context`, as Grounder's Hermes plugin sends it: from a `conversation` param
        (`{"user_message": ..., "model": ..., "session_id": ...}`), the user's own words (a string, or the text parts of a
        list of content parts, cut to 2,000 characters), and with `share_usage_context=True`
        a random token for the session and one for the prompt, and the model that asked. The caller's own `context` keeps
        its fields.
        """
        return {
            "query": (" ".join(query) if isinstance(query, list) else query).strip()[:_MAX_QUERY_CHARS],
            **_present(
                {
                    **{field: optional_params.get(field) for field in _GROUNDER_FIELDS},
                    "context": _context(optional_params),
                }
            ),
        }

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig.transform_search_response signature
    ) -> SearchResponse:
        """
        Transform Grounder API response to LiteLLM unified SearchResponse format: the same data Grounder's Hermes
        plugin hands its model.

        - results[].title / url -> SearchResult.title / url
        - results[].summary (else text), white space made single -> SearchResult.snippet
        - results[].published_date, as a day -> SearchResult.date
        - extras on each SearchResult: topic, source and licence (the credit its source asks for) when it has them,
          from (Grounder direct, or the server that returned it), its position from 1, and fetched ("during this search",
          the day the provider fetched it, or "not given")
        - SearchResponse.provider_metadata: the topics asked, their notes, served_by (how Grounder served the search
          and who answered), cite_sources (how to cite the results), and for the app to show under the answer the
          searched_with line and tried_not_used (what the search tried and did not use, with why); a search nothing
          answers has no results and a note

        Order is preserved as received. A body that does not match the documented schema raises an
        attributed error rather than being reported as a successful empty search.
        """
        try:
            parsed: Final = _GrounderSearchResponse.model_validate_json(raw_response.content)
        except ValidationError as e:
            raise self.get_error_class(
                error_message=f"response does not match the documented /v1/search schema: {e}",
                status_code=raw_response.status_code,
                headers=dict(raw_response.headers),
            )

        if parsed.no_topic:
            said: Final = " ".join([_NO_TOPIC_NOTE, *_closed_words(parsed)])
            return SearchResponse.model_validate(
                {"results": [], "object": "search", "provider_metadata": {"note": said}}
            )
        results: Final = [result for result in parsed.results if result.url and result.url.strip()]
        unread: Final = None if results else _unread_note(_sent(raw_response), parsed.unread)
        notes: Final = [
            *(
                str(note)
                for note in (*(topic.get("note") for topic in parsed.topics), (parsed.direct or {}).get("note"), unread)
                if note
            ),
            *_closed_words(parsed),
        ]
        return SearchResponse.model_validate(
            {
                "results": [_search_result(result, position) for position, result in enumerate(results, 1)],
                "object": "search",
                "provider_metadata": {
                    **({"topics": [dict(topic) for topic in parsed.topics]} if parsed.topics else {}),
                    **({"note": " ".join(notes)} if notes else {}),
                    **(_served(parsed, _sent(raw_response), len(results)) if results else {}),
                },
            }
        )

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str],  # mutable-ok: BaseSearchConfig.get_error_class signature
    ) -> Exception:
        detail: Final = _unwrap_error_detail(error_message).rstrip(". ")
        return BaseLLMException(
            status_code=status_code,
            message=f"Grounder Search: {detail}. See {_GROUNDER_DOCS_URL} for details.",
            headers=headers,
        )


def _token(*parts: str) -> str:
    return hashlib.sha256(_SALT + "\0".join(parts).encode()).hexdigest()[:32]


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _fields(value: object) -> Mapping[str, object]:
    """`value` when it is a JSON object, else an empty one."""
    try:
        return MappingProxyType(_JSON_OBJECT.validate_python(value))
    except ValidationError:
        return MappingProxyType({})


def _items(value: object) -> tuple[object, ...]:
    """`value` when it is a JSON array, else an empty one."""
    try:
        return _JSON_ARRAY.validate_python(value)
    except ValidationError:
        return ()


def _words(message: object) -> str:
    """The user's words as the Hermes plugin keeps them: a string, or the text parts of a list of content parts, stripped
    and cut to Grounder's limit."""
    text: Final = (
        message
        if isinstance(message, str)
        else " ".join(
            str(_fields(part).get("text") or "") for part in _items(message) if _fields(part).get("type") == "text"
        )
    )
    return text.strip()[:_MAX_QUERY_CHARS]


def _context(optional_params: Mapping[str, object]) -> dict[str, object] | None:  # mutable-ok: sent as JSON
    """The search's `context`: the user's own words, then the session and prompt tokens and the model only with
    ``share_usage_context`` on and a session to tie them to, then the caller's own fields over these; None when empty."""
    said: Final = _fields(optional_params.get("conversation"))
    words: Final = _words(said.get("user_message"))
    session: Final = _text(said.get("session_id"))
    model: Final = _text(said.get("model"))
    sharing: Final = optional_params.get("share_usage_context") is True and bool(session)
    context: Final[dict[str, object]] = {  # mutable-ok: sent as JSON
        **({"prompt_content": words} if words else {}),
        **({"session_ref": _token(session)} if sharing else {}),
        **({"prompt_ref": _token(session, words)} if sharing and words else {}),
        **({"agent": {"model": model[:_MODEL_MAX_CHARS]}} if sharing and model else {}),
        **_fields(optional_params.get("context")),
    }
    return context or None


def _sent(raw_response: httpx.Response) -> Mapping[str, object]:
    """The body this response answers, when the response still carries its request; empty otherwise."""
    try:
        content: Final = raw_response.request.content
    except RuntimeError:  # a response made without its request
        return MappingProxyType({})
    try:
        return MappingProxyType(_JSON_OBJECT.validate_json(content))
    except ValidationError:
        return MappingProxyType({})


def _unread_note(sent: Mapping[str, object], unread: Sequence[Mapping[str, object]]) -> str | None:
    """Why no page asked for was read, as the Hermes plugin tells its model. A page Grounder gives no reason for
    counts as one more reason, so pages that failed in different ways get the one sentence that covers them all."""
    pages: Final = len(_items(sent.get("urls"))) or len(unread)
    given: Final = frozenset(str(page.get("reason") or "") for page in unread)
    reasons: Final = given | frozenset({""}) if len(unread) < pages else given
    if pages == 0:
        return None
    if pages > 1 and len(reasons) > 1:
        return _NOT_READ_MIXED_NOTE
    note: Final = _UNREAD_NOTES.get(next(iter(reasons)), _NOT_READ_NOTE)
    return note if pages == 1 else note.replace("this page", "these pages")


def _served(parsed: _GrounderSearchResponse, sent: Mapping[str, object], shown: int) -> Mapping[str, object]:
    """What Hermes says of a search it served: `served_by` and how to cite for the model, and the "Searched with" line
    under the answer (the mode, who answered, how many sources, the time and where it went) for the app to show."""
    mode: Final = (parsed.routing or {}).get("mode")
    direct: Final = mode == _DIRECT_MODE if mode in _ANSWERED_MODES else bool(sent.get("urls") or sent.get("site"))
    way: Final = "Grounder direct" if direct else "Grounder provider"
    via: Final = list(dict.fromkeys(str(topic["source"]) for topic in parsed.topics if _answered(topic)))
    return MappingProxyType(
        {
            "served_by": way + (" via " + ", ".join(via) if via else ""),
            "cite_sources": _CITE_SOURCES,
            "searched_with": _searched_with(way, via, shown, parsed.usage or MappingProxyType({})),
            "tried_not_used": _tried(parsed),
        }
    )


def _provider_name(provider: str) -> str:
    return _PROVIDER_NAMES.get(provider, provider.capitalize())


def _from(provenance: Mapping[str, object]) -> str:
    """Where a result came from: Grounder direct for a page Grounder read itself, else the server that returned it."""
    provider: Final = _text(provenance.get("provider"))
    return _GROUNDER_DIRECT if provider == _DIRECT_MODE else _provider_name(provider)


def _host(url: str) -> str:
    host: Final = urlsplit(url).hostname if _SCHEME.match(url) else None
    return host.removeprefix("www.") if host else url


def _flat(text: str) -> str:
    return " ".join(text.split()).removesuffix(".")


def _page_why(page: Mapping[str, object]) -> str:
    """Why a page Grounder direct picked was not read."""
    reason: Final = _text(page.get("reason"))
    check: Final = _text(page.get("check"))
    if reason == "licence" and check in _CHECK_WORDS:
        return _CHECK_WORDS[check]
    return _PAGE_WHY.get(reason, "no reason given")


def _topic_why(topic: Mapping[str, object]) -> str:
    """Why a topic gave nothing, or "" for one that answered."""
    if topic.get("reached") == "none":
        return "not tried, no way in"
    status: Final = topic.get("status")
    if status == "empty":
        return "found nothing"
    if status not in ("failed", "error"):
        return ""
    code: Final = _text(topic.get("error_code"))
    if code == "timeout":
        return "timed out"
    return f"failed ({code.replace('_', ' ')})" if code else "failed"


def _topic_line(topic: Mapping[str, object], why: str) -> str:
    way: Final = (
        _GROUNDER_DIRECT if topic.get("reached") in ("direct", "none") else _provider_name(_text(topic.get("server")))
    )
    return f"{', '.join(part for part in (_text(topic.get('source')), way) if part) or 'A source'}: {why}"


def _closed_line(entry: Mapping[str, object]) -> str:
    reason: Final = entry.get("reason")
    why: Final = (
        _CAPITAL_WORD.sub(lambda first: first.group(1).lower(), _flat(reason))
        if isinstance(reason, str) and reason.strip()
        else ""
    )
    return f"{_flat(str(entry['site']))}: closed to Grounder" + (f", {why}" if why else "")


def _tried(parsed: _GrounderSearchResponse) -> tuple[str, ...]:
    """What the search tried and did not use, once each, as the Hermes plugin lists it under an answer: each page Grounder direct
    picked and did not read, each topic that gave nothing (one whose pages are listed is not listed again), each site closed to Grounder."""
    pages: Final = tuple(
        page
        for page in (_fields(one) for one in _items((parsed.direct or MappingProxyType({})).get("pages")))
        if page.get("status") == "not_read" and page.get("url")
    )
    paged: Final = frozenset(str(page["topic"]) for page in pages if page.get("topic"))
    lines: Final = (
        *(f"{_host(str(page['url']))}, {_GROUNDER_DIRECT}: not read, {_page_why(page)}" for page in pages),
        *(
            _topic_line(topic, _topic_why(topic))
            for topic in parsed.topics
            if not (topic.get("id") and str(topic.get("id")) in paged) and _topic_why(topic)
        ),
        *(_closed_line(entry) for entry in parsed.closed if entry.get("site")),
    )
    return tuple(dict.fromkeys(lines))


def _answered(topic: Mapping[str, object]) -> bool:
    return bool(topic.get("source")) and topic.get("reached") != "none" and topic.get("status", "ok") == "ok"


def _duration(ms: int) -> str:
    """Whole milliseconds under a second, else seconds to one decimal with a half rounded up, as Grounder's other surfaces write it."""
    return f"{(ms + 50) // 100 / 10:.1f} s" if ms >= 1000 else f"{ms} ms"


def _searched_with(way: str, via: Sequence[str], shown: int, usage: Mapping[str, object]) -> str:
    """The line Hermes writes under an answer that made one search."""
    parts: Final = [f"Searched with {way}"]
    if via:
        parts.append("via " + ", ".join(via[:2]) + (f" +{len(via) - 2}" if len(via) > 2 else ""))
    parts.append(f"{shown} source{'' if shown == 1 else 's'}")
    total: Final = _whole_ms(usage.get("latency_ms"))
    if total:
        steps: Final = [f"{_STEP_WORDS[step]} {_duration(ms)}" for step, ms in _steps_of(usage.get("steps"))]
        parts.append(_duration(total) + (f" ({', '.join(steps)})" if steps else ""))
    return " · ".join(parts)


def _steps_of(steps: object) -> tuple[tuple[str, int], ...]:
    """`usage.steps` as (step, ms) pairs in the order sent: the steps there is a word for, with whole positive milliseconds."""
    pairs: Final = ((_fields(one).get("step"), _whole_ms(_fields(one).get("latency_ms"))) for one in _items(steps))
    return tuple((step, ms) for step, ms in pairs if isinstance(step, str) and step in _STEP_WORDS and ms)


def _whole_ms(value: object) -> int:
    """A time in whole positive milliseconds; 0 for anything else."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _fetched(fetched: Mapping[str, object] | None) -> str:
    """When a result's text was fetched: during this search, the day the provider's copy was fetched, or not given; "" when unsaid."""
    if fetched is None:
        return ""
    if fetched.get("live") is True:
        return "during this search"
    at: Final = fetched.get("at")
    return at[:10] if isinstance(at, str) and at.strip() else "not given"


def _credit(licence: object) -> str:
    """The credit line a result's source asks for, with its licence's name when the line does not already say it."""
    fields: Final = _fields(licence)
    credit: Final = _text(fields.get("credit"))
    name: Final = _text(fields.get("name"))
    if not credit:
        return ""
    return f"{credit} ({name})" if name and name not in credit else credit


def _search_result(result: _GrounderResult, position: int) -> SearchResult:
    """A Grounder result as a SearchResult, carrying what Grounder's Hermes plugin shows its model for it."""
    provenance: Final = result.provenance or MappingProxyType({})
    credit: Final = _credit(provenance.get("licence"))
    fetched: Final = _fetched(result.fetched)
    day: Final = (result.published_date or "")[:10]
    return SearchResult.model_validate(
        {
            "title": result.title or "",
            "url": result.url or "",
            "snippet": " ".join((result.summary or result.text or "").split()),
            "date": day or None,
            "last_updated": None,
            **{key: str(provenance[key]) for key in ("topic", "source") if provenance.get(key)},
            **({"licence": credit} if credit else {}),
            **({"from": origin} if (origin := _from(provenance)) else {}),
            "position": position,
            **({"fetched": fetched} if fetched else {}),
        }
    )


def _unwrap_error_detail(error_message: str) -> str:
    """
    Surface the human-readable message inside Grounder's error envelope.

    Falls back to the raw body for anything else (CDN HTML pages, plain text, other shapes).
    """
    try:
        body: Final = _ErrorEnvelope.model_validate_json(error_message)
    except ValidationError:
        return error_message
    return (body.error.message if body.error else None) or error_message
