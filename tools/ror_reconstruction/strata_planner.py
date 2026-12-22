"""Strata planner: choose one reconstruction profile via injected or local model."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_SUMMARY_MAX = 5200
_REASON_MAX = 280
_KEYS = {"profile", "reason"}
_TOKENS = ("prompt_tokens", "completion_tokens")
_REPLY = (
    'Reply with ONLY compact JSON {"profile":"...","reason":"..."}: no markdown, '
    "no code, no extra keys, reason nonempty, at most 280 characters."
)
PLANNER_SYSTEM = (
    "You are the Strata reconstruction planner: from the sprite statistics pick "
    "exactly one profile from options to rebuild the layers. " + _REPLY
)
CRITIC_SYSTEM = (
    "You are the Strata reconstruction critic: earlier attempts failed, so pick "
    "exactly one profile from options least likely to repeat them. " + _REPLY
)


def _check_inputs(summary, options):
    if not isinstance(summary, dict):
        raise ValueError("summary must be a dict")
    if not isinstance(options, list) or not options:
        raise ValueError("options must be a nonempty list")
    for name in options:
        if not isinstance(name, str) or not name.isascii() or not name.strip():
            raise ValueError("options must be nonempty ASCII names")
    if len(set(options)) != len(options):
        raise ValueError("options must be distinct")
    try:
        payload = json.dumps(summary, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValueError("summary must be JSON-able") from exc
    if len(payload) > _SUMMARY_MAX:
        raise ValueError("summary JSON exceeds 5200 characters")


def _messages(summary, options, critic):
    user = {"stats": summary, "options": options}
    if "profiles" in summary:
        user["profiles"] = summary["profiles"]
    return [
        {"role": "system", "content": CRITIC_SYSTEM if critic else PLANNER_SYSTEM},
        {"role": "user", "content": json.dumps(user, sort_keys=True, separators=(",", ":"))},
    ]


def _unwrap(result):
    if not isinstance(result, tuple) or len(result) != 2:
        raise ValueError("send must return (message, usage)")
    message, usage = result
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError("message must be a dict with string content")
    if not isinstance(usage, dict):
        raise ValueError("usage must be a dict")
    tokens = {}
    for key in _TOKENS:
        value = usage.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("usage token counts must be ints")
        tokens[key] = value
    return message["content"], tokens


def _parse(content, usage, options):
    try:
        data = json.loads(content.strip())
    except json.JSONDecodeError as exc:
        raise ValueError("model reply is not valid JSON") from exc
    if not isinstance(data, dict) or set(data) != _KEYS:
        raise ValueError("model reply needs exactly profile and reason keys")
    profile, reason = data["profile"], data["reason"]
    if not isinstance(profile, str) or profile not in options:
        raise ValueError("model reply profile is not among options")
    if not isinstance(reason, str) or not reason.strip() or len(reason) > _REASON_MAX:
        raise ValueError("model reply reason must be a short nonempty string")
    return {"profile": profile, "reason": reason, "usage": usage}


def _local_send(messages):
    script = Path.home() / ".codex" / "skills" / "strata-pair" / "scripts" / "local.py"
    spec = importlib.util.spec_from_file_location("strata_pair_local", script)
    if spec is None or spec.loader is None:
        raise ValueError("local.py cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ensure()
    return module.chat(messages, limit=2500)


def choose(summary, options, *, critic=False, send=None):
    """Pick one profile: {"profile", "reason", "usage"}; send is injected."""
    _check_inputs(summary, options)
    if send is not None and not callable(send):
        raise ValueError("send must be callable")
    messages = _messages(summary, options, critic)
    sender = _local_send if send is None else send
    error = None
    for _ in range(2):
        result = sender(messages)
        try:
            content, usage = _unwrap(result)
            return _parse(content, usage, options)
        except (ValueError, json.JSONDecodeError) as exc:
            error = exc
    raise ValueError("model reply invalid after one retry") from error
