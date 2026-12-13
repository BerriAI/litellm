import meteorjson
from fastapi.responses import JSONResponse
from typing_extensions import override


class MeteorJSONResponse(JSONResponse):
    @override
    def render(self, content: object) -> bytes:
        return meteorjson.dumps(content, option=meteorjson.OPT_NON_STR_KEYS | meteorjson.OPT_SERIALIZE_NUMPY)
