"""Single-field mutations derived from the JSON Schemas.

Walking the schema (not the instance) decides what gets mutated, so a field added to a
schema is mutated without touching the tests; ``schema_paths`` lists every path the
schema defines so the tests can assert none was missed. Paths use ``/`` between member
names, ``[]`` for array items and ``<content>`` for a base64 ``contentSchema`` payload.
"""

from __future__ import annotations

import base64
import copy
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from referencing import Registry

from clara_receipts import jcs

HEX_PATTERNS = ("^[0-9a-f]{64}$", "^[0-9a-f]{40}$")
SIG_PATTERN = "^[A-Za-z0-9+/_-]{86}==$"


@dataclass(frozen=True)
class Mutation:
    path: str
    desc: str
    value: Any


class Walker:
    def __init__(self, registry: Registry, root_schema: dict):
        self.registry = registry
        self.root = root_schema

    def resolve(self, schema: dict, base: dict) -> tuple[dict, dict]:
        """Follow ``$ref`` (local or by ``$id``) until a schema without one; returns (schema, its document)."""
        while "$ref" in schema:
            ref = schema["$ref"]
            if ref.startswith("#"):
                doc = base
                target = doc
                for part in ref[2:].split("/") if len(ref) > 1 else []:
                    target = target[part]
                schema = target
            else:
                doc = self.registry.contents(ref)
                schema = doc
                base = doc
        return schema, base

    # Static walk: every path the schema defines.
    def schema_paths(self, schema: dict | None = None, base: dict | None = None, path: str = "") -> set[str]:
        schema, base = self.resolve(schema or self.root, base or self.root)
        out = {path} if path else set()
        for branch in schema.get("oneOf", []):
            out |= self.schema_paths(branch, base, path)
        if "contentSchema" in schema:
            out |= self.schema_paths(schema["contentSchema"], base, f"{path}/<content>")
        for name, sub in schema.get("properties", {}).items():
            out |= self.schema_paths(sub, base, f"{path}/{name}")
        if "items" in schema:
            out |= self.schema_paths(schema["items"], base, f"{path}/[]")
        return out

    def example(self, schema: dict, base: dict) -> Any:
        schema, base = self.resolve(schema, base)
        if "const" in schema:
            return schema["const"]
        if "enum" in schema:
            return schema["enum"][0]
        if "oneOf" in schema:
            return self.example(schema["oneOf"][0], base)
        t = schema.get("type")
        if t == "object":
            return {k: self.example(s, base) for k, s in schema["properties"].items()}
        if t == "array":
            return []
        if t == "integer":
            return max(schema.get("minimum", 0), 1)
        if t == "null":
            return None
        if t == "string":
            if schema.get("pattern") == HEX_PATTERNS[0]:
                return "ab" * 32
            if schema.get("pattern") == HEX_PATTERNS[1]:
                return "ab" * 20
            return "x"
        raise AssertionError(f"no example for {schema}")

    def mutations(self, value: Any, schema: dict | None = None, base: dict | None = None, path: str = "") -> Iterator[Mutation]:
        """Every mutation yields the whole node at ``path`` replaced, ready to splice into its parent."""
        schema, base = self.resolve(schema or self.root, base or self.root)
        if "oneOf" in schema:
            from jsonschema import Draft202012Validator

            matching = []
            for branch in schema["oneOf"]:
                v = Draft202012Validator({**branch, "$defs": base.get("$defs", {})}, registry=self.registry)
                matching.append(v.is_valid(value))
            assert matching.count(True) == 1, (path, value)
            for branch, ok in zip(schema["oneOf"], matching, strict=True):
                if ok:
                    yield from self.mutations(value, branch, base, path)
                else:
                    yield Mutation(path, "switch oneOf branch", self.example(branch, base))
            return
        if "enum" in schema:
            for other in schema["enum"]:
                if other != value:
                    yield Mutation(path, f"enum {value!r} -> {other!r}", other)
            yield Mutation(path, "value outside enum", f"{value}x")
            return
        if "const" in schema:
            c = schema["const"]
            yield Mutation(path, "const changed", c + "x" if isinstance(c, str) else None)
            return
        if "contentSchema" in schema:
            decoded = jcs.loads(base64.b64decode(value))
            for m in self.mutations(decoded, schema["contentSchema"], base, f"{path}/<content>"):
                yield Mutation(m.path, m.desc, base64.b64encode(jcs.dumps(m.value)).decode("ascii"))
            raw = bytearray(base64.b64decode(value))
            raw[len(raw) // 2] ^= 0x01
            yield Mutation(path, "flip one bit of the raw payload", base64.b64encode(bytes(raw)).decode("ascii"))
            return
        t = schema.get("type")
        if t == "object":
            for name, sub in schema["properties"].items():
                for m in self.mutations(value[name], sub, base, f"{path}/{name}"):
                    yield Mutation(m.path, m.desc, {**value, name: m.value})
                yield Mutation(f"{path}/{name}", "member removed", {k: v for k, v in value.items() if k != name})
            yield Mutation(path or "/", "unknown member added", {**value, "x_unknown": None})
        elif t == "array":
            for i, item in enumerate(value):
                for m in self.mutations(item, schema["items"], base, f"{path}/[]"):
                    yield Mutation(m.path, f"[{i}] {m.desc}", value[:i] + [m.value] + value[i + 1 :])
            if value:
                yield Mutation(path, "last item removed", value[:-1])
                yield Mutation(path, "first item duplicated", [copy.deepcopy(value[0])] + value)
                if len(value) > 1:
                    yield Mutation(path, "first item removed", value[1:])
                if len(value) > 1 and value[0] != value[1]:
                    yield Mutation(path, "first two items swapped", [value[1], value[0]] + value[2:])
            else:
                yield Mutation(path, "item appended", [self.example(schema["items"], base)])
        elif t == "string":
            pattern = schema.get("pattern")
            if pattern in HEX_PATTERNS:
                yield Mutation(path, "first hex digit changed", _bump_hex(value, 0))
                yield Mutation(path, "last hex digit changed", _bump_hex(value, -1))
                yield Mutation(path, "upper-cased", value.upper() if value != value.upper() else value[:-1] + "A")
            elif pattern == SIG_PATTERN:
                raw = bytearray(base64.b64decode(value))
                for i in (0, len(raw) - 1):
                    flipped = bytearray(raw)
                    flipped[i] ^= 0x80
                    yield Mutation(path, f"signature byte {i} flipped", base64.b64encode(bytes(flipped)).decode("ascii"))
            else:
                yield Mutation(path, "character appended", value + "x")
                if len(value) > 1:
                    yield Mutation(path, "last character dropped", value[:-1])
            yield Mutation(path, "wrong type", 0)
        elif t == "integer":
            yield Mutation(path, "+1", value + 1)
            if value > 0:
                yield Mutation(path, "-1", value - 1)
            yield Mutation(path, "wrong type", str(value))
        elif t == "null":
            return
        else:
            raise AssertionError(f"mutation generator does not handle {schema} at {path}")


def _bump_hex(s: str, i: int) -> str:
    chars = list(s)
    chars[i] = "0" if chars[i] != "0" else "1"
    return "".join(chars)
