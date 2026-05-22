"""
Helpers for reducing MCP tool schema token footprint without changing behavior.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

DROP_TOP_LEVEL_KEYS = {"title", "icons", "execution", "annotations"}
DROP_SCHEMA_KEYS = {
    "$id",
    "$schema",
    "examples",
    "default",
    "deprecated",
    "readOnly",
    "writeOnly",
    "title",
}
KEEP_PROPERTY_KEYS = {
    "type",
    "description",
    "enum",
    "const",
    "items",
    "properties",
    "required",
    "additionalProperties",
    "oneOf",
    "anyOf",
    "allOf",
    "format",
    "minimum",
    "maximum",
    "minLength",
    "maxLength",
    "pattern",
}


def slim_tool_schema(tool_schema: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with nonessential display metadata removed."""
    slim = {
        key: deepcopy(value)
        for key, value in tool_schema.items()
        if key not in DROP_TOP_LEVEL_KEYS
    }
    if "inputSchema" in slim and isinstance(slim["inputSchema"], dict):
        slim["inputSchema"] = _slim_json_schema(slim["inputSchema"], is_property=False)
    return slim


def _slim_json_schema(schema: dict[str, Any], is_property: bool) -> dict[str, Any]:
    allowed = KEEP_PROPERTY_KEYS if is_property else None
    result = {}
    for key, value in schema.items():
        if key in DROP_SCHEMA_KEYS:
            continue
        if allowed is not None and key not in allowed:
            continue

        if key == "properties" and isinstance(value, dict):
            result[key] = {
                prop_name: _slim_json_schema(prop_schema, is_property=True)
                if isinstance(prop_schema, dict)
                else prop_schema
                for prop_name, prop_schema in value.items()
            }
        elif key in {"items", "additionalProperties"} and isinstance(value, dict):
            result[key] = _slim_json_schema(value, is_property=True)
        elif key in {"oneOf", "anyOf", "allOf"} and isinstance(value, list):
            result[key] = [
                _slim_json_schema(item, is_property=True)
                if isinstance(item, dict)
                else item
                for item in value
            ]
        else:
            result[key] = value
    return result
