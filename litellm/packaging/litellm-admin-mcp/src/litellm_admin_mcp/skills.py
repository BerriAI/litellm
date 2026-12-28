"""Translate Skills Hub and plugin multipart forms without accepting local paths."""
import base64
from copy import deepcopy
from io import BytesIO
import json
from zipfile import ZipFile


FORM_TOOLS = {"upload_plugin", "upload_skill", "replace_skill_archive", "replace_skill_submission_archive", "scan_skill"}
ARCHIVE_TOOLS = {"download_plugin_archive", "download_skill_archive", "download_skill_version", "download_skill_submission"}
MAX_ARCHIVE_BYTES = 10 * 1024 * 1024


def form_schema(schema: dict) -> dict:
    body = deepcopy(schema)
    fields = body["properties"]
    if "file" not in fields:
        raise KeyError("file")
    fields["file"] = {
        "type": "object", "additionalProperties": False,
        "description": "Supply SKILL.md with name and description in YAML front matter, or a complete base64 ZIP.",
        "properties": {
            "skill_md": {"type": "string", "minLength": 1, "maxLength": MAX_ARCHIVE_BYTES},
            "zip_base64": {"type": "string", "minLength": 1, "maxLength": 4 * ((MAX_ARCHIVE_BYTES + 2) // 3)},
        },
        "oneOf": [{"required": ["skill_md"]}, {"required": ["zip_base64"]}],
    }
    # FastAPI describes Json[Model] as a JSON string with a nested contentSchema.
    for key in ("metadata", "source"):
        if key in fields:
            field = fields[key]
            options = [option for option in field.get("anyOf", [field]) if "contentSchema" in option]
            if len(options) != 1:
                raise KeyError("contentSchema")
            fields[key] = options[0]["contentSchema"]
    if "source" in fields:
        body["oneOf"] = [{"required": ["file"]}, {"required": ["source"]}]
    body["additionalProperties"] = False
    return body


def archive_bytes(file: dict) -> bytes:
    if "skill_md" in file:
        buffer = BytesIO()
        with ZipFile(buffer, "w") as archive:
            archive.writestr("SKILL.md", file["skill_md"])
        content = buffer.getvalue()
    else:
        content = base64.b64decode(file["zip_base64"], validate=True)
    if len(content) > MAX_ARCHIVE_BYTES:
        raise ValueError("Skill exceeds the gateway upload limit")
    return content


def form_parts(body: dict) -> dict:
    # Use filename-less parts for scalars so a source-only scan is multipart too.
    parts = {}
    for key, value in body.items():
        if key == "file":
            parts[key] = ("skill.zip", archive_bytes(value), "application/zip")
        elif value is not None:
            parts[key] = (None, json.dumps(value) if key in {"metadata", "source"} else str(value))
    return parts
