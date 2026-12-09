"""Minimal JSON-Schema validator for tool arguments.

Why hand-rolled: we need the *specific* subset OpenAI function-calling uses
(object/array/string/number/boolean, required, properties, additionalProperties,
items, enum). Pulling in a full jsonschema dependency to check tool kwargs is
overkill, and the important behaviour is the strictness:

    unknown argument -> ERROR, not silently ignored

A typo like `max_pages` -> `max_page` that is silently dropped shows up later as
"the parameter was set but had no effect", which is very hard to localise.
"""

from __future__ import annotations

from typing import Any

_TYPE_MAP: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list, tuple),
    "string": (str,),
    "integer": (int,),          # bool is handled separately (bool is an int subclass)
    "number": (int, float),
    "boolean": (bool,),
    "null": (type(None),),
}


def validate(instance: Any, schema: dict[str, Any], *, path: str = "$") -> list[str]:
    """Return a list of human-readable problems (empty = valid)."""
    problems: list[str] = []
    if not isinstance(schema, dict):
        return problems

    declared = schema.get("type")
    if declared:
        expected = _TYPE_MAP.get(declared)
        if expected is not None:
            # int is not a valid `boolean`
            if isinstance(instance, bool) and declared != "boolean":
                problems.append(f"{path}: expected {declared}, got boolean")
            elif not isinstance(instance, expected):
                problems.append(
                    f"{path}: expected {declared}, got {type(instance).__name__}")

    if "enum" in schema and instance not in schema["enum"]:
        problems.append(f"{path}: must be one of {schema['enum']}, got {instance!r}")

    if isinstance(instance, dict):
        props: dict[str, Any] = schema.get("properties") or {}
        for name in schema.get("required") or []:
            if name not in instance:
                problems.append(f"{path}: missing required property {name!r}")
        # Strictness rule:
        #   * a TYPED object (declares `properties`) is CLOSED — an undeclared key
        #     is almost always a typo, never an intentional extension;
        #   * an OPAQUE object (`{"type": "object"}` with no properties) accepts
        #     anything — it is a payload such as a parsed document, not a parameter.
        if "additionalProperties" in schema:
            extra_ok = schema["additionalProperties"]
        elif props:
            extra_ok = False
        else:
            extra_ok = True
        if extra_ok is False:
            unknown = sorted(set(instance) - set(props))
            if unknown:
                allowed = sorted(props) or "<none>"
                problems.append(
                    f"{path}: unknown argument(s) {unknown}; allowed: {allowed}")
        elif isinstance(extra_ok, dict):
            for name, value in instance.items():
                if name not in props:
                    problems.extend(validate(value, extra_ok, path=f"{path}.{name}"))
        for name, sub in props.items():
            if name in instance:
                problems.extend(validate(instance[name], sub, path=f"{path}.{name}"))

    if isinstance(instance, (list, tuple)):
        items = schema.get("items")
        if isinstance(items, dict):
            for idx, value in enumerate(instance):
                problems.extend(validate(value, items, path=f"{path}[{idx}]"))

    return problems


def coerce_defaults(instance: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Fill declared defaults. Explicit `None` is preserved (it means "unset")."""
    out = dict(instance)
    for name, sub in (schema.get("properties") or {}).items():
        if name not in out and isinstance(sub, dict) and "default" in sub:
            out[name] = sub["default"]
    return out