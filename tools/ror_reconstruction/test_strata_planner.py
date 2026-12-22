"""Contract tests for strata_planner.choose; the model transport is always injected."""
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from strata_planner import choose

OPTS = ["fast", "balanced", "deep"]
LOCAL_SRC = (
    "import json, pathlib\n"
    "T = pathlib.Path(__file__).with_name('trace.txt')\n"
    "def ensure():\n"
    "    with T.open('a') as fh:\n"
    "        fh.write('ensure\\n')\n"
    "def chat(messages, limit=None):\n"
    "    with T.open('a') as fh:\n"
    "        fh.write(json.dumps({'limit': limit}) + '\\n')\n"
    "    return {'content': json.dumps({'profile': 'fast', 'reason': 'local'})}, "
    "{'prompt_tokens': 1, 'completion_tokens': 1}\n"
)

def stats(**over):
    data = {"sprites": {"count": 3, "avg_area": 120}, "previous_failures": []}
    data.update(over)
    return data

def reply(profile, reason="compact reason"):
    return {"content": json.dumps({"profile": profile, "reason": reason})}, {"prompt_tokens": 5, "completion_tokens": 3}

def scripted(*replies):
    calls = []

    def send(messages):
        calls.append(messages)
        item = replies[len(calls) - 1]
        if isinstance(item, Exception):
            raise item
        return item

    return send, calls

def bad_reply(**fields):
    return {"content": json.dumps(fields)}

def bad_reply_in_tuple(**fields):
    return {"content": json.dumps(fields)}, {"prompt_tokens": 5, "completion_tokens": 3}

class ChooseTests(unittest.TestCase):
    def test_planner_returns_contract_shape(self):
        send, calls = scripted(reply("balanced"))
        out = choose(stats(), OPTS, send=send)
        self.assertEqual(sorted(out), ["profile", "reason", "usage"])
        self.assertIn(out["profile"], OPTS)
        self.assertTrue(isinstance(out["reason"], str) and out["reason"].strip() and len(out["reason"]) <= 280)
        self.assertEqual(out["usage"], {"prompt_tokens": 5, "completion_tokens": 3})
        self.assertTrue(all(type(v) is int for v in out["usage"].values()))
        prompt = json.dumps(calls[0])
        for name in OPTS:
            self.assertIn(name, prompt)

    def test_profiles_are_described_when_present(self):
        send, calls = scripted(reply("deep"))
        choose(stats(profiles={"deep": {"sprites": 1, "area": 900}}), OPTS, send=send)
        self.assertIn("deep", json.dumps(calls[0]))

    def test_critic_uses_different_instructions(self):
        send, calls = scripted(reply("fast"), reply("fast"))
        choose(stats(), OPTS, send=send)
        choose(stats(), OPTS, critic=True, send=send)
        self.assertNotEqual(json.dumps(calls[0]), json.dumps(calls[1]))

    def test_bad_input_rejected_before_send(self):
        cases = [([], OPTS), ("text", OPTS), (7, OPTS), ({"sprites": {1, 2}}, OPTS),
                 ({"sprites": object()}, OPTS), (stats(blob="x" * 5200), OPTS),
                 (stats(), []), (stats(), None), (stats(), "fast"), (stats(), ["a", "a"]),
                 (stats(), ["a", 1]), (stats(), ["na\u00efve"]), (stats(), [""])]
        for summary, options in cases:
            send, calls = scripted(reply("fast"))
            with self.assertRaises(ValueError):
                choose(summary, options, send=send)
            self.assertEqual(calls, [])

    def test_invalid_output_rejected_and_retried_once(self):
        bad = [{}, {"content": "plain text"}, bad_reply(profile="ghost", reason="x"),
               bad_reply(profile="fast", reason=""), bad_reply(profile="fast", reason="ok", extra=1),
               bad_reply(profile=3, reason="ok"), bad_reply_in_tuple(profile="ghost", reason="x"),
               bad_reply_in_tuple(profile="fast", reason=""), bad_reply_in_tuple(profile=3, reason="ok"),
               ({"content": "plain text"}, {"prompt_tokens": 5, "completion_tokens": 3})]
        for item in bad:
            send, calls = scripted(item, item)
            with self.assertRaises(ValueError):
                choose(stats(), OPTS, send=send)
            self.assertEqual(len(calls), 2)

    def test_retry_recovers_when_second_reply_is_valid(self):
        send, calls = scripted({"content": "{oops"}, reply("deep"))
        out = choose(stats(), OPTS, send=send)
        self.assertEqual((out["profile"], len(calls)), ("deep", 2))

    def test_transport_errors_are_not_retried(self):
        send, calls = scripted(RuntimeError("transport down"))
        with self.assertRaises(RuntimeError):
            choose(stats(), OPTS, send=send)
        self.assertEqual(len(calls), 1)

    def test_raw_model_output_is_not_echoed(self):
        bad = {"content": "RAW-MODEL-OUTPUT"}
        send, _ = scripted(bad, bad)
        with self.assertRaises(ValueError) as caught:
            choose(stats(), OPTS, send=send)
        self.assertNotIn("RAW-MODEL-OUTPUT", str(caught.exception))

    def test_missing_send_uses_local_skill_module(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = pathlib.Path(tmp)
            scripts = home / ".codex" / "skills" / "strata-pair" / "scripts"
            scripts.mkdir(parents=True)
            (scripts / "local.py").write_text(LOCAL_SRC, encoding="utf-8")
            with mock.patch.object(pathlib.Path, "home", return_value=home):
                choose(stats(), OPTS)
            trace = (scripts / "trace.txt").read_text(encoding="utf-8")
            self.assertIn("ensure", trace)
            self.assertIn('"limit": 2500', trace)
