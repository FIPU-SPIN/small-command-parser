"""Rules for reading the JSON answer and comparing it with the correct action, product and quantity."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

SCHEMA_KEYS = frozenset({"action", "product", "quantity"})
FENCED_JSON_PATTERN = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.IGNORECASE | re.DOTALL
)


def validate_payload(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("JSON value must be an object.")

    actual_keys = set(value)
    if actual_keys != SCHEMA_KEYS:
        missing = sorted(SCHEMA_KEYS.difference(actual_keys))
        unexpected = sorted(actual_keys.difference(SCHEMA_KEYS))
        details: list[str] = []
        if missing:
            details.append(f"missing keys: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected keys: {', '.join(unexpected)}")
        raise ValueError("Schema key mismatch (" + "; ".join(details) + ").")

    action = value["action"]
    product = value["product"]
    quantity = value["quantity"]
    if not isinstance(action, str) or not action.strip():
        raise ValueError("'action' must be a non-empty string.")
    if not isinstance(product, str) or not product.strip():
        raise ValueError("'product' must be a non-empty string.")
    if not isinstance(quantity, int) or isinstance(quantity, bool):
        raise ValueError("'quantity' must be an integer.")

    return {"action": action, "product": product, "quantity": quantity}


def extract_json(text: str) -> dict[str, Any]:
    """Return a schema-valid JSON object from a plain or fenced model response.

    Markdown code fences are accepted, but prose surrounding the JSON object and
    non-schema keys are rejected so schema adherence remains meaningful.
    """

    if not isinstance(text, str):
        raise ValueError("Model response must be text.")

    candidate = text.strip()
    fenced_match = FENCED_JSON_PATTERN.match(candidate)
    if fenced_match:
        candidate = fenced_match.group(1).strip()
    else:
        candidate = re.sub(r"^\s*```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\s*```\s*$", "", candidate).strip()

    if not candidate:
        raise ValueError("Model response is empty.")

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON: {error.msg}.") from error
    return validate_payload(payload)


def normalize_text(value: str) -> str:
    return " ".join(value.split()).casefold()


def canonical_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "action": normalize_text(payload["action"]),
        "product": normalize_text(payload["product"]),
        "quantity": payload["quantity"],
    }


def matches_ground_truth(prediction: Mapping[str, Any], ground_truth: Mapping[str, Any]) -> bool:
    return canonical_payload(prediction) == canonical_payload(ground_truth)
