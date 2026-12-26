"""The page where a person gives LiteLLM their own key for a service, signed in to LiteLLM as themselves."""

import hashlib
import hmac
from dataclasses import dataclass
from html import escape
from typing import Final
from urllib.parse import urlencode

from fastapi import Request
from fastapi.responses import HTMLResponse, RedirectResponse

from litellm.proxy.mcp_server.oauth_utils import get_request_base_url
from litellm.proxy.services.catalog import Service, other_hosts, service_url
from litellm.proxy.services.connections import given_for
from litellm.types.proxy.services import SERVICES_ROUTE

_HEADERS: Final = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
    ),
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}

_STYLE: Final = """
:root { color-scheme: light dark; font: 16px/1.5 system-ui, sans-serif }
body { max-width: 30rem; margin: 12vh auto 0; padding: 0 1rem }
dt { font-size: .85rem; opacity: .7 } dd { margin: 0 0 .75rem; overflow-wrap: anywhere }
label { display: block; margin-top: 1.5rem }
input { box-sizing: border-box; width: 100%; padding: .6rem; margin: .25rem 0 1rem; font: inherit }
button { padding: .55rem 1.1rem; font: inherit; cursor: pointer }
.said { padding: .6rem .8rem; border: 1px solid; border-radius: .4rem }
"""


@dataclass(frozen=True, slots=True)
class SignedIn:
    user_id: str
    cookie: str


def page_seal(secret: str, person: SignedIn, service: Service) -> str:
    """Ties a form to this sign-in and to the address the page showed, so no other site can post it, and a key typed
    for one address is never saved for another."""
    message: Final = "\n".join((person.user_id, person.cookie, service.service_id, given_for(service.definition)))
    return hmac.digest(hashlib.sha256(secret.encode()).digest(), message.encode(), "sha256").hex()


def sign_in(request: Request, name: str) -> RedirectResponse:
    back: Final = urlencode({"return_to": f"{request.scope.get('root_path') or ''}{SERVICES_ROUTE}/{name}/connect"})
    return RedirectResponse(f"{get_request_base_url(request)}/sso/key/generate?{back}", status_code=303)


def message_page(message: str, status_code: int) -> HTMLResponse:
    return _page("LiteLLM", f"<p class=said>{escape(message)}</p>", status_code)


def connect_page(
    service: Service, person: SignedIn, seal: str, *, connected: bool, said: str | None = None, status_code: int = 200
) -> HTMLResponse:
    definition: Final = service.definition
    addresses: Final = ", ".join((service_url(definition), *other_hosts(definition)))
    state: Final = "Connected" if connected else "Not connected"
    hidden: Final = f'<input type=hidden name=seal value="{escape(seal)}">'
    disconnect: Final = (
        f"<form method=post>{hidden}<button name=action value=disconnect>Disconnect</button></form>"
        if connected
        else ""
    )
    body: Final = f"""
<h1>{escape(definition.name)}</h1>
{f"<p class=said role=status>{escape(said)}</p>" if said else ""}
<dl>
<dt>Address the key is sent to</dt><dd>{escape(addresses)}</dd>
<dt>Signed in as</dt><dd>{escape(person.user_id)}</dd>
<dt>Status</dt><dd>{state}</dd>
</dl>
<p>Agents that work for you can use this key through LiteLLM. They never see it, and no one can read it back.</p>
<form method=post autocomplete=off>{hidden}
<label for=key>{"New key" if connected else "Your key"}</label>
<input id=key name=key type=password autocomplete=off spellcheck=false required>
<button name=action value=connect>{"Replace key" if connected else "Connect"}</button>
</form>
{disconnect}"""
    return _page(f"Connect {definition.name}", body, status_code)


def _page(title: str, body: str, status_code: int) -> HTMLResponse:
    head: Final = f"<meta charset=utf-8><meta name=viewport content='width=device-width'><title>{escape(title)}</title>"
    return HTMLResponse(
        f"<!doctype html><html lang=en><head>{head}<style>{_STYLE}</style></head><body>{body}</body></html>",
        status_code=status_code,
        headers=_HEADERS,
    )
