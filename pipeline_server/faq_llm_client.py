"""Shared transport for FAQ chat completions across workers and subprocesses."""

import base64
import fcntl
import hashlib
import json
import random
import tempfile
import time
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests


_RATE_FILE = Path(tempfile.gettempdir()) / "faq-llm-next-request"
_INVALID_RESPONSE_FILE = Path(tempfile.gettempdir()) / "faq-llm-invalid-response.json"
_RESPONSE_SAMPLE_BYTES = 8192
_REQUEST_INTERVAL = 0.18  # Shared pacing below MiniMax's 350 requests/minute limit.
_MAX_ATTEMPTS = 6
_READ_TIMEOUT_SECONDS = 300
_MIN_OUTPUT_TOKENS = 20_480
_RATE_LIMIT_INITIAL_DELAY = 60
_RATE_LIMIT_MAX_DELAY = 300
_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


def _update_request_slot(delay=None):
    """Reserve a send slot or extend the cooldown shared by all FAQ workers."""
    with _RATE_FILE.open("a+", encoding="ascii") as state:
        fcntl.flock(state, fcntl.LOCK_EX)
        state.seek(0)
        next_request = float(state.read() or 0)
        now = time.monotonic()
        if delay is None and next_request > now:
            return next_request - now

        deadline = now + _REQUEST_INTERVAL if delay is None else max(next_request, now + delay)
        state.seek(0)
        state.truncate()
        state.write(str(deadline))
        state.flush()
        return 0


def _retry_after(response):
    value = response.headers.get("Retry-After")
    if not value:
        return 0
    try:
        return max(0, float(value))
    except ValueError:
        try:
            return max(0, parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError, OverflowError):
            return 0


def _record_invalid_response(response, error, attempt):
    body = response.content
    metadata = {
        "timestamp_unix": time.time(),
        "attempt": attempt,
        "status": response.status_code,
        "headers": {
            name: response.headers[name]
            for name in (
                "Content-Type", "Content-Length", "Content-Encoding", "Transfer-Encoding",
                "X-Request-ID", "Request-ID", "X-Trace-ID",
            )
            if name in response.headers
        },
        "body_bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
        "json_error": error.msg,
        "json_error_position": error.pos,
    }
    sample = {
        **metadata,
        "body_prefix_base64": base64.b64encode(body[:_RESPONSE_SAMPLE_BYTES]).decode("ascii"),
    }
    if len(body) > _RESPONSE_SAMPLE_BYTES:
        tail_start = max(_RESPONSE_SAMPLE_BYTES, len(body) - _RESPONSE_SAMPLE_BYTES)
        sample["body_tail_offset"] = tail_start
        sample["body_tail_base64"] = base64.b64encode(body[tail_start:]).decode("ascii")

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=_INVALID_RESPONSE_FILE.parent, delete=False,
        ) as sample_file:
            temp_path = Path(sample_file.name)
            json.dump(sample, sample_file)
        temp_path.replace(_INVALID_RESPONSE_FILE)
        metadata["sample_file"] = str(_INVALID_RESPONSE_FILE)
    except OSError as exc:
        metadata["sample_write_error"] = type(exc).__name__
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    print(f"[LLM] Invalid response: {json.dumps(metadata)}", flush=True)


def chat_completion(http, url, payload, api_key):
    payload = {**payload, "max_tokens": max(payload.get("max_tokens", 0), _MIN_OUTPUT_TOKENS)}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    rate_limit_hits = 0
    for attempt in range(_MAX_ATTEMPTS):
        while wait := _update_request_slot():
            time.sleep(wait)
        backoff = 2 ** attempt + random.random()
        response = None
        try:
            with http.post(url, headers=headers, json=payload, timeout=(10, _READ_TIMEOUT_SECONDS)) as response:
                status = response.status_code
                if status not in _RETRYABLE_STATUS:
                    response.raise_for_status()
                    message = response.json()["choices"][0]["message"]
                    return message.get("content") or message.get("reasoning") or message.get("reasoning_content") or ""
                if status == 429:
                    backoff = min(_RATE_LIMIT_INITIAL_DELAY * 2 ** rate_limit_hits, _RATE_LIMIT_MAX_DELAY)
                    rate_limit_hits += 1
                delay = max(backoff, _retry_after(response))
                if status == 429:
                    _update_request_slot(delay)
                if attempt == _MAX_ATTEMPTS - 1:
                    response.raise_for_status()
                reason = f"HTTP {status}"
        except (
            requests.Timeout,
            requests.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
            requests.exceptions.JSONDecodeError,
        ) as exc:
            if response is not None and isinstance(exc, requests.exceptions.JSONDecodeError):
                _record_invalid_response(response, exc, attempt + 1)
            if attempt == _MAX_ATTEMPTS - 1:
                if isinstance(exc, requests.exceptions.JSONDecodeError):
                    raise RuntimeError(
                        f"LLM returned invalid JSON after {_MAX_ATTEMPTS} attempts"
                    ) from None
                raise
            delay = backoff
            reason = type(exc).__name__
        print(f"[LLM] {reason}; retrying in {delay:.1f}s", flush=True)
        time.sleep(delay)
