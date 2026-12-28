from typing import Final

import meteorjson
from fastapi import Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing_extensions import override


class MeteorJSONResponse(JSONResponse):
    @override
    def render(self, content: object) -> bytes:
        return meteorjson.dumps(content, option=meteorjson.OPT_NON_STR_KEYS | meteorjson.OPT_SERIALIZE_NUMPY)


def rendered_model_response(result: object, fastapi_response: Response) -> object:
    """
    The response FastAPI builds for a returned pydantic model, without `jsonable_encoder` walking the dumped model
    a second time in Python, which costs about 0.7 microseconds per value and dominates a large embeddings response.
    """
    if not isinstance(result, BaseModel):
        return result
    rendered: Final = MeteorJSONResponse(
        result.model_dump(mode="json", by_alias=True), status_code=fastapi_response.status_code or 200
    )
    rendered.headers.raw.extend(fastapi_response.headers.raw)
    return rendered
