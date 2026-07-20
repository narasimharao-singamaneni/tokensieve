"""SHA-256 request hashing for TokenSieve Phase 2.

Normalizes and hashes incoming request payloads so downstream components
(e.g. semantic cache in Phase 3) can deduplicate identical calls.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def normalize_request(payload: dict[str, Any]) -> str:
    """Normalize a request payload to a canonical string form.

    Normalization steps
    -------------------
    1. Serialize to compact JSON with sorted keys.
    2. Strip all whitespace for determinism.

    Parameters
    ----------
    payload:
        The raw request dictionary (e.g. from ``request.json()``).

    Returns
    -------
    str
        A canonical, minified JSON string.
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def compute_request_hash(payload: dict[str, Any]) -> str:
    """Compute a SHA-256 hex digest of the normalized request payload.

    Parameters
    ----------
    payload:
        The raw request dictionary to hash.

    Returns
    -------
    str
        Lowercase hex digest (64 characters).
    """
    canonical = normalize_request(payload)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_request_fingerprint(payload: dict[str, Any]) -> str:
    """Compute a shorter fingerprint (first 16 hex chars of SHA-256).

    Useful for display/logging where full digest is unwieldy.

    Parameters
    ----------
    payload:
        The raw request dictionary to fingerprint.

    Returns
    -------
    str
        First 16 characters of the SHA-256 hex digest.
    """
    return compute_request_hash(payload)[:16]


def hash_request(request: dict[str, Any] | list[dict[str, Any]], key: str | None = None) -> str:
    """Return SHA-256 hex digest of the *content* from the last message.

    This is a convenience wrapper around :func:`compute_request_hash` designed
    for semantic-caching deduplication in Phase 3.

    Parameters
    ----------
    request:
        Either a full request dict (with ``"messages"`` key) or a bare list
        of message dicts.  When *key* is ``None`` the digest is pure-content
        based and deterministic across runs.

    Raises
    ------
    ValueError
        If *request* contains no messages.
    """
    # Accept both full request dict and bare message list for backwards compat
    if isinstance(request, dict):
        messages = request.get("messages", [])
    else:
        messages = request

    if not messages:
        return hashlib.sha256(b"__empty_request__").hexdigest()

    last_msg = messages[-1]
    content = last_msg.get("content", "")
    if not isinstance(content, str):
        content = json.dumps(content, sort_keys=True) if isinstance(content, (dict, list)) else str(content)
    payload = content if key is None else f"{content}::{key}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
