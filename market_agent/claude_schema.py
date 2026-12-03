"""JSON schemas for Claude structured outputs: the one place unsupported keywords are adapted.

The OpenAI paths send strict JSON schemas (``text.format``). Claude's
structured outputs (``output_config.format``) accept the same core (types,
``properties``/``required``, ``enum``, ``const``, ``anyOf``, ``allOf``,
``$ref``/``$defs``, ``additionalProperties: false``) but not numerical
constraints (``minimum``, ``maximum``, ``exclusiveMinimum``,
``exclusiveMaximum``, ``multipleOf``), string length constraints
(``minLength``, ``maxLength``), complex array constraints (``maxItems``,
``uniqueItems``, ``minItems`` above 1) or string formats outside the
documented list (claude-api skill, "JSON Schema Limitations").

:func:`unwrap_format` takes the schema out of the OpenAI ``text.format`` envelope
(``name``, ``strict``). :func:`claude_output_schema` removes exactly the keywords
above, sets ``additionalProperties: false`` on objects with declared
``properties`` that leave it open, and returns the removed keywords' paths.
:func:`schema_violations` re-checks the removed constraints on the parsed
answer against the *original* schema, so relaxing the wire schema never
relaxes what the trader accepts: a violation is a malformed answer (no trade),
as the Anthropic SDK's own ``messages.parse`` would treat it.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping

UNSUPPORTED_KEYWORDS = frozenset({
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "minLength", "maxLength", "maxItems", "uniqueItems", "minProperties", "maxProperties",
    "patternProperties", "propertyNames", "contains", "minContains", "maxContains",
})
SUPPORTED_STRING_FORMATS = frozenset({
    "date-time", "time", "date", "duration", "email", "hostname", "uri", "ipv4", "ipv6", "uuid",
})
_ENVELOPE_KEYS = frozenset({"name", "strict", "description"})


def unwrap_format(text_format: Mapping[str, Any]) -> Mapping[str, Any]:
    """The JSON schema inside an OpenAI ``text.format`` (``{"type": "json_schema", "schema": ...}``)."""
    schema = text_format.get("schema")
    if text_format.get("type") == "json_schema" and isinstance(schema, Mapping):
        return schema
    return {key: value for key, value in text_format.items() if key not in _ENVELOPE_KEYS}


def claude_output_schema(schema: Mapping[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    """``(wire schema, removed keyword paths)`` for ``output_config.format``."""
    removed: list[str] = []

    def adapt(node: Any, path: str) -> Any:
        if isinstance(node, list):
            return [adapt(item, f"{path}[{index}]") for index, item in enumerate(node)]
        if not isinstance(node, Mapping):
            return node
        result: dict[str, Any] = {}
        for key, value in node.items():
            here = f"{path}/{key}"
            if key in UNSUPPORTED_KEYWORDS:
                removed.append(here)
                continue
            if key == "minItems" and isinstance(value, int) and value > 1:
                removed.append(here)
                continue
            if key == "format" and isinstance(value, str) and value not in SUPPORTED_STRING_FORMATS:
                removed.append(here)
                continue
            if key in {"properties", "$defs", "definitions"} and isinstance(value, Mapping):
                result[key] = {name: adapt(child, f"{here}/{name}") for name, child in value.items()}
            else:
                result[key] = adapt(value, here)
        # An object with declared properties must close them; an open object without
        # properties (``{"type": "object"}``) is left as it is.
        if "properties" in result and result.get("additionalProperties") is not False:
            if "additionalProperties" in result:
                removed.append(f"{path}/additionalProperties")
            result["additionalProperties"] = False
        return result

    return adapt(copy.deepcopy(dict(schema)), "#"), tuple(removed)


def _resolve(node: Mapping[str, Any], root: Mapping[str, Any]) -> Mapping[str, Any]:
    ref = node.get("$ref")
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return node
    target: Any = root
    for part in ref[2:].split("/"):
        if not isinstance(target, Mapping) or part not in target:
            return node
        target = target[part]
    return target if isinstance(target, Mapping) else node


def _type_matches(expected: Any, value: Any) -> bool:
    names = expected if isinstance(expected, list) else [expected]
    for name in names:
        if name == "null" and value is None:
            return True
        if name == "boolean" and isinstance(value, bool):
            return True
        if name == "integer" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if name == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if name == "string" and isinstance(value, str):
            return True
        if name == "array" and isinstance(value, list):
            return True
        if name == "object" and isinstance(value, Mapping):
            return True
    return False


def schema_violations(schema: Mapping[str, Any], value: Any, *, root: Mapping[str, Any] | None = None,
                      path: str = "$", depth: int = 0) -> list[str]:
    """Violations of the constraints :func:`claude_output_schema` removes (bounds, lengths, item counts)."""
    root = schema if root is None else root
    if depth > 32:
        return []
    node = _resolve(schema, root)
    problems: list[str] = []
    branches = node.get("anyOf") or node.get("oneOf")
    if isinstance(branches, list) and branches:
        results = [schema_violations(branch, value, root=root, path=path, depth=depth + 1)
                   for branch in branches if isinstance(branch, Mapping)
                   and ("type" not in _resolve(branch, root) or _type_matches(_resolve(branch, root)["type"], value))]
        if results and all(results):
            problems.extend(results[0])
    for branch in node.get("allOf") or ():
        if isinstance(branch, Mapping):
            problems.extend(schema_violations(branch, value, root=root, path=path, depth=depth + 1))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(node.get("minimum"), (int, float)) and value < node["minimum"]:
            problems.append(f"{path} below minimum {node['minimum']}")
        if isinstance(node.get("maximum"), (int, float)) and value > node["maximum"]:
            problems.append(f"{path} above maximum {node['maximum']}")
        if isinstance(node.get("exclusiveMinimum"), (int, float)) and value <= node["exclusiveMinimum"]:
            problems.append(f"{path} not above {node['exclusiveMinimum']}")
        if isinstance(node.get("exclusiveMaximum"), (int, float)) and value >= node["exclusiveMaximum"]:
            problems.append(f"{path} not below {node['exclusiveMaximum']}")
    if isinstance(value, str):
        if isinstance(node.get("minLength"), int) and len(value) < node["minLength"]:
            problems.append(f"{path} shorter than {node['minLength']}")
        if isinstance(node.get("maxLength"), int) and len(value) > node["maxLength"]:
            problems.append(f"{path} longer than {node['maxLength']}")
    if isinstance(value, list):
        if isinstance(node.get("minItems"), int) and len(value) < node["minItems"]:
            problems.append(f"{path} has fewer than {node['minItems']} items")
        if isinstance(node.get("maxItems"), int) and len(value) > node["maxItems"]:
            problems.append(f"{path} has more than {node['maxItems']} items")
        items = node.get("items")
        if isinstance(items, Mapping):
            for index, item in enumerate(value):
                problems.extend(schema_violations(items, item, root=root, path=f"{path}[{index}]", depth=depth + 1))
    if isinstance(value, Mapping):
        properties = node.get("properties")
        if isinstance(properties, Mapping):
            for name, child in properties.items():
                if name in value and isinstance(child, Mapping):
                    problems.extend(schema_violations(child, value[name], root=root, path=f"{path}.{name}",
                                                      depth=depth + 1))
    return problems


__all__ = ["SUPPORTED_STRING_FORMATS", "UNSUPPORTED_KEYWORDS", "claude_output_schema", "schema_violations",
           "unwrap_format"]
