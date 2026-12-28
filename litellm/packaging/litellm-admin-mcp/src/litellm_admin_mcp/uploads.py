"""Bounded inline files for admin forms. Never accept a path or URL."""
import base64


PROMPT = "convert_prompt_file_to_json"
FILE_TOOLS = {"upload_logo", "upload_ui_theme_asset", PROMPT}
IMAGE_TYPES = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "svg": "image/svg+xml"}
MAX_BYTES = 1024 * 1024


def file_schema(name: str, schema: dict) -> dict:
    if set(schema["properties"]) != {"file"} or schema["properties"]["file"].get("type") != "string":
        raise TypeError("Unsupported upload form")
    if name == PROMPT:
        fields = {"prompt_text": {"type": "string", "minLength": 1, "maxLength": MAX_BYTES}}
    else:
        fields = {
            "extension": {"type": "string", "enum": list(IMAGE_TYPES)},
            "image_base64": {"type": "string", "minLength": 1, "maxLength": 4 * ((MAX_BYTES + 2) // 3)},
        }
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def file_parts(name: str, body: dict) -> dict:
    if name == PROMPT:
        filename, media, raw = "input.prompt", "text/plain", body["prompt_text"].encode()
    else:
        extension = body["extension"]
        filename, media = "asset." + extension, IMAGE_TYPES[extension]
        raw = base64.b64decode(body["image_base64"], validate=True)
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("Expected a nonempty file up to 1 MiB")
    return {"file": (filename, raw, media)}
