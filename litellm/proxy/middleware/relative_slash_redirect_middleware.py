from typing import Final

from pydantic import TypeAdapter
from starlette.datastructures import URL, MutableHeaders
from starlette.responses import RedirectResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_PATH: Final = TypeAdapter(str)


class RelativeSlashRedirectMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_relative_redirect(message: Message) -> None:
            if message["type"] == "http.response.start" and message["status"] == 307:
                headers: Final = MutableHeaders(scope=message)
                path: Final = _PATH.validate_python(scope["path"])
                slash_path: Final = path.rstrip("/") if path.endswith("/") else path + "/"
                if slash_path.startswith("/") and not slash_path.startswith("//"):
                    target: Final = URL(scope={**scope, "path": slash_path})
                    location: Final = headers.get("location")
                    if (
                        location is not None
                        and target.netloc
                        and location == RedirectResponse(target).headers["location"]
                    ):
                        headers["location"] = location.removeprefix(f"{target.scheme}://{target.netloc}")
            await send(message)

        await self.app(scope, receive, send_with_relative_redirect)
